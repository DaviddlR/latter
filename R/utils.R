

# UTILS


create_validation_set = function(x, validation_proportion) {
  n_samples <- nrow(x)
  validation_size <- floor(validation_proportion * n_samples)

  # Check if there is enough rows for validation
  if (validation_size < 1) {
    stop("'validation' = ", validation_proportion, " leaves no rows for validation with ", n_samples,
         " rows. Use at least ", signif(1 / n_samples, 2), ", or 0 to train without validation.", call. = FALSE)
  }

  val_indices <- sample(seq_len(n_samples), size=validation_size)

  x_val <- x[val_indices, , drop=FALSE]
  x_train <- x[-val_indices, , drop=FALSE]

  return(list(
    x_tr = x_train,
    x_val = x_val
  ))
}



# Corrupt a batch by replacing, for each element, N = number_of_rows * corruption_rate columns with values given by other in-batch instances
corrupt_batch = function(x, corruption_rate) {
  batch_size <- x$size(1)
  num_features <- x$size(2)

  mask <- torch::torch_rand_like(x) < corruption_rate

  random_indices <- torch::torch_randint(
    low = 1,
    high = batch_size + 1,  # 1 and +1 because R indices start at 1
    size = c(batch_size, num_features),
    device = x$device,
    dtype = torch::torch_long()
  )

  x_random <- torch::torch_gather(x, dim=1, index = random_indices)

  x_corrupted <- torch::torch_where(mask, x_random, x)

  return(list(
    x_corrupted = x_corrupted,
    mask = mask
  ))
}





#' Detect the binary columns of the training data
#'
#' A column is binary if it has at most two different values. It does not matter which values they are, so a one-hot column
#' is detected even if it was standardized afterwards (it still has two values). Constant columns count as binary.
#'
#' @param x A matrix (or data frame) of numerical columns.
#'
#' @returns A \code{logical} vector with one element per column. \code{TRUE} = binary.
#' @noRd
subtab_detect_binary_columns <- function(x) {

  x <- as.matrix(x)

  vapply(seq_len(ncol(x)), function(j) {
    values <- x[, j]
    length(unique(values[!is.na(values)])) <= 2
  }, logical(1))
}


#' Which columns of each view can receive noise
#'
#' @param view_indices Output of \code{subtab_view_indices()}, [n_views, view_width].
#' @param binary_columns Output of \code{subtab_detect_binary_columns()}, one element per column of the data.
#' @param noise_on_binary \code{Boolean}. If \code{TRUE}, every column can be corrupted (official behaviour) and the result is \code{NULL}.
#'   If \code{FALSE}, binary columns are excluded.
#' @param device Device of the tensor.
#'
#' @returns \code{NULL} (everything can be corrupted) or a boolean \code{torch_tensor} [n_views, view_width]. \code{TRUE} = can be corrupted.
#' @noRd
subtab_noise_eligibility <- function(view_indices, binary_columns, noise_on_binary = FALSE, device = "cpu") {

  if (noise_on_binary) return(NULL)

  eligible <- matrix(!binary_columns[view_indices], nrow = nrow(view_indices))

  torch::torch_tensor(eligible, dtype = torch::torch_bool(), device = device)
}




#' Add noise to the views
#'
#' @param x_views A \code{torch_tensor} [n_views * B, view_width] with the cropped views (output of \code{subtab_crop_views()}).
#' @param n_views Number of views.
#' @param noise_type \code{Character}. Available options are \code{["swap_noise", "gaussian_noise", "zero_out"]}.
#' @param masking_ratio \code{Numeric} in [0, 1]. Probability of corrupting each element.
#' @param noise_level \code{Numeric}. Standard deviation of the Gaussian noise. Only for \code{"gaussian_noise"}.
#' @param eligible \code{NULL} or a boolean \code{torch_tensor} [n_views, view_width] (output of \code{subtab_noise_eligibility()}).
#'   Elements that are not eligible are never corrupted.
#'
#' @returns A \code{torch_tensor} [n_views * B, view_width]. The input is not modified.
#' @noRd
subtab_add_noise <- function(
    x_views,
    n_views,
    noise_type = c("swap_noise", "gaussian_noise", "zero_out"),
    masking_ratio = 0.3,
    noise_level = 0.1,
    eligible = NULL
  ) {

  noise_type <- match.arg(noise_type)

  # Validation
  if (!is.numeric(masking_ratio) || length(masking_ratio) != 1 || masking_ratio < 0 || masking_ratio > 1) {
    stop("'masking_ratio' must be in [0, 1]", call. = FALSE)
  }
  if (!is.numeric(noise_level) || length(noise_level) != 1 || noise_level < 0) {
    stop("'noise_level' must be >= 0", call. = FALSE)
  }

  batch_size <- x_views$size(1) %/% n_views
  view_width <- x_views$size(2)

  # [n_views * B, w] -> [n_views, B, w]. It works because the rows are ordered view by view
  x <- x_views$reshape(c(n_views, batch_size, view_width))

  # Value that would replace each element
  replacement <- switch(
    noise_type,

    swap_noise = {
      permutation <- torch::torch_argsort(torch::torch_rand(n_views, batch_size, view_width, device = x$device), dim = 2)
      torch::torch_gather(x, dim = 2, index = permutation)  # out[k, b, j] = x[k, permutation[k, b, j], j]
    },

    gaussian_noise = x + torch::torch_randn_like(x) * noise_level,

    zero_out = torch::torch_zeros_like(x)
  )

  corrupt <- torch::torch_rand_like(x) < masking_ratio

  # Columns that must not be corrupted. eligible [n_views, w] -> [n_views, 1, w] to broadcast over the rows
  if (!is.null(eligible)) corrupt <- corrupt & eligible$unsqueeze(2)

  noisy <- torch::torch_where(corrupt, replacement, x)

  noisy$reshape(c(n_views * batch_size, view_width))
}





# Get information about categorical variables for transforming them to integers.
# If metadata is null, the method collect it from the training set. Else, it uses
# the metadata to transform new data (validation and test)
encode_categorical_data = function(data, metadata = NULL) {

  # If metadata is null, create it from data (should be training dataset)
  if (is.null(metadata)) {
    # Identify categorical and numerical columns
    cat_cols <- names(data)[sapply(data, function(col) is.factor(col) || is.character(col))]
    num_cols <- setdiff(names(data), cat_cols)

    cat_levels <- list()  # For each categorical column, a vector with its different possible values
    cat_dims <- integer()  # For each categorical column, an integer indicating the number of possible values

    # Get levels
    for (i in seq_along(cat_cols)) {
      col <- cat_cols[i]

      lvls <- if (is.factor(data[[col]])) levels(data[[col]]) else unique(data[[col]])
      cat_levels[[col]] <- lvls
      cat_dims[[col]] <- length(lvls)
    }

    # Store metadata
    metadata <- list(
      cat_cols = cat_cols,
      num_cols = num_cols,
      cat_levels = cat_levels,
      cat_dims = cat_dims
    )
  }


  # Transform data using the metadata from the training set
  data_processed <- data

  for (col in metadata$cat_cols) {
    known_levels <- metadata$cat_levels[[col]]

    possible_integer <- as.integer(factor(data_processed[[col]], levels = known_levels))

    # Manage unknown categories
    possible_integer[is.na(possible_integer)] <- length(known_levels) + 1
    data_processed[[col]] <- possible_integer

  }

  # Reorder the data so that numerical columns appear first
  first_columns <- c(metadata$num_cols, metadata$cat_cols)
  data_processed <- data_processed[, c(first_columns, setdiff(names(data_processed), first_columns)), drop = FALSE]

  return(list(
    "data_processed" = data_processed,
    "metadata_for_cat" = metadata
  ))


}


# GPU or CPU

# Device (CPU or GPU)
cuda_available <- function() {
  torch::cuda_is_available()
}


#' Choose the device for training or inference
#'
#' @param device \code{"auto"} (GPU if available, else CPU), \code{"cpu"} or \code{"cuda"}.
#' @returns \code{"cpu"} or \code{"cuda"}.
#' @noRd
resolve_device <- function(device = "auto") {

  # Check if the device is correct
  check_choice(device, "device", c("auto", "cpu", "cuda"))

  # Let the computer choose
  if (device == "auto") {
    return(if (cuda_available()) "cuda" else "cpu")
  }

  # If cuda selected but not available, error
  if (device == "cuda" && !cuda_available()) {
    stop("'device' = \"cuda\", but no CUDA GPU is available. Use \"cpu\" or \"auto\".", call. = FALSE)
  }

  return(device)
}


#' luz accelerator for a device
#'
#' @param device Device in which the model will be trained. Output of "resolve_device".
#' @noRd
device_accelerator <- function(device) {
  luz::accelerator(cpu = identical(device, "cpu"))
}






# Validation helpers

check_number <- function(x, arg, min = -Inf, max = Inf, min_inclusive = TRUE, max_inclusive = TRUE) {
  ok <- is.numeric(x) && length(x) == 1 && !is.na(x) &&
    (if (min_inclusive) x >= min else x > min) &&
    (if (max_inclusive) x <= max else x < max)

  if (!ok) {
    left <- if (min_inclusive) "[" else "("
    right <- if (max_inclusive) "]" else ")"
    stop("'", arg, "' must be a single number in ", left, min, ", ", max, right, ".", call. = FALSE)
  }
  invisible(x)
}

check_count <- function(x, arg, min = 1) {
  if (!is.numeric(x) || length(x) != 1 || is.na(x) || x != round(x) || x < min) {
    stop("'", arg, "' must be a single integer >= ", min, ".", call. = FALSE)
  }
  invisible(as.integer(x))
}

check_counts <- function(x, arg, min = 1) {
  if (!is.numeric(x) || length(x) < 1 || anyNA(x) || any(x != round(x)) || any(x < min)) {
    stop("'", arg, "' must be a vector of integers >= ", min, ".", call. = FALSE)
  }
  invisible(as.integer(x))
}

check_choice <- function(x, arg, choices) {
  if (!is.character(x) || length(x) != 1 || !x %in% choices) {
    stop("'", arg, "' must be one of: ", paste0("\"", choices, "\"", collapse = ", "), ".", call. = FALSE)
  }
  invisible(x)
}

check_flag <- function(x, arg) {
  if (!is.logical(x) || length(x) != 1 || is.na(x)) {
    stop("'", arg, "' must be TRUE or FALSE.", call. = FALSE)
  }
  invisible(x)
}

check_string <- function(x, arg) {
  if (!is.character(x) || length(x) != 1 || is.na(x) || !nzchar(x)) {
    stop("'", arg, "' must be a single non-empty string.", call. = FALSE)
  }
  invisible(x)
}


#' Check the data used to train an extractor
#'
#' @param data The training data.
#' @param exclude_columns Columns that are not used.
#' @noRd
check_training_data <- function(data, exclude_columns) {
  if (!is.data.frame(data)) {
    stop("'dataframe_train' must be a data.frame.", call. = FALSE)
  }

  if (!is.null(exclude_columns)) {
    if (!is.character(exclude_columns)) {
      stop("'exclude_columns' must be a character vector with names of columns.", call. = FALSE)
    }

    unknown_columns <- setdiff(exclude_columns, names(data))

    if (length(unknown_columns) > 0) {
      stop("'exclude_columns' has columns that are not in the data: ",
           paste(unknown_columns, collapse = ", "), ".", call. = FALSE)
    }
  }

  used_columns <- setdiff(names(data), exclude_columns)

  if (length(used_columns) == 0) {
    stop("There are no columns left to train the extractor. Check 'exclude_columns'.", call. = FALSE)
  }

  if (nrow(data) < 2) {
    stop("The training data must have at least 2 rows.", call. = FALSE)
  }

  check_no_missing(data[, used_columns, drop = FALSE])

  invisible(data)
}



#' Check that there are no missing or infinite values
#'
#' @param data A \code{data.frame} with the columns used by the extractor.
#' @noRd
check_no_missing <- function(data) {

  has_missing <- vapply(data, function(col) anyNA(col) || (is.numeric(col) && any(is.infinite(col))), logical(1))

  if (any(has_missing)) {
    stop("The data has missing or infinite values in these columns: ", paste(names(data)[has_missing], collapse = ", "),
         ". Remove or impute them first, e.g. with recipes::step_impute_mean() or recipes::step_impute_mode().",
         call. = FALSE)
  }

  invisible(data)
}







