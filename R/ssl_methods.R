# Configuration of the self-supervised methods

# Each method have a constructor (scarf(), vime(), binning() and subtab()).
# The object only stores the hyperparameters of the pretext task and of the networks.
# The training is not implemented here.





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



#' INternal constructor
#'
#' Structure with class = "latter method"
#'
#' @param name Lower-case name of the method
#' @param label Name used in printed output
#' @param params Named list with the hyperparameters of the method
#'
#' @returns An object of class \code{c("latter_<name>", "latter_method")}.
#' @noRd
new_latter_method <- function(name, label, params) {
  return (
    structure(
      list(name = name, label = label, params = params),
      class = c(paste0("latter_", name), "latter_method")
    )
  )
}






# SCARF

#' SCARF configuration (Bahri et al., 2022)
#'
#' Hyperparameters of SCARF. Pass the result to the
#' \code{method} argument of \code{fit_extractor()} or \code{step_extract_latent()}.
#'
#' @param corruption_rate Fraction of the features of each row that are
#'   replaced by values drawn from their empirical marginal distribution.
#'   Default: \code{0.6}.
#' @param temperature Temperature of the NT-Xent contrastive loss. Default: \code{1}.
#' @param encoder_hidden_dim,encoder_layers Width and number of layers of the
#'   encoder. Default: \code{256} and \code{4}.
#' @param head_hidden_dim,head_layers Width and number of layers of the
#'   pretraining (projection) head. Default: \code{256} and \code{2}.
#' @param dropout Dropout probability in the encoder and head. Default: \code{0}.
#' @param learning_rate Learning rate of Adam. Default: \code{0.001}.
#'
#' @returns An object of class \code{latter_scarf}.
#'
#'
#' @examples
#' scarf()
#' scarf(corruption_rate = 0.4, temperature = 0.5)
#' @export
scarf <- function(corruption_rate = 0.6,
                  temperature = 1,
                  encoder_hidden_dim = 256,
                  encoder_layers = 4,
                  head_hidden_dim = 256,
                  head_layers = 2,
                  dropout = 0,
                  learning_rate = 1e-3) {

  check_number(corruption_rate, "corruption_rate", min = 0, max = 1)
  check_number(temperature, "temperature", min = 0, min_inclusive = FALSE)
  check_number(dropout, "dropout", min = 0, max = 1, max_inclusive = FALSE)
  check_number(learning_rate, "learning_rate", min = 0, min_inclusive = FALSE)

  new_latter_method("scarf", "SCARF", list(
    corruption_rate = corruption_rate,
    temperature = temperature,
    encoder_hidden_dim = check_count(encoder_hidden_dim, "encoder_hidden_dim"),
    encoder_layers = check_count(encoder_layers, "encoder_layers"),
    head_hidden_dim = check_count(head_hidden_dim, "head_hidden_dim"),
    head_layers = check_count(head_layers, "head_layers"),
    dropout = dropout,
    learning_rate = learning_rate
  ))


}




# VIME

#' VIME configuration
#'
#' Hyperparameters of the self-supervised part of VIME (Yoon et al., 2020).
#'
#' @param corruption_rate Probability \eqn{p_m} of masking (corrupting) each
#'   feature. Default: \code{0.3}.
#' @param alpha Weight of the feature reconstruction loss relative to the mask
#'   estimation loss. Default: \code{2}.
#' @param learning_rate Learning rate. Default: \code{0.001}
#'
#' @returns An object of class \code{latter_vime}.
#'
#'
#' @examples
#' vime()
#' vime(corruption_rate = 0.5, alpha = 1)
#' @export
vime <- function(corruption_rate = 0.3,
                 alpha = 2,
                 learning_rate = 1e-3) {

  check_number(corruption_rate, "corruption_rate", min = 0, max = 1)
  check_number(alpha, "alpha", min = 0)
  check_number(learning_rate, "learning_rate", min = 0, min_inclusive = FALSE)

  new_latter_method("vime", "VIME", list(
    corruption_rate = corruption_rate,
    alpha = alpha,
    learning_rate = learning_rate
  ))
}



# BINNING

#' Binning configuration
#'
#' Hyperparameters of "Binning as a pretext task" (Lee et al., 2024).
#'
#' @param n_bins Maximum number of bins \eqn{T} per feature. Default: \code{10}.
#' @param objective Pretext objective. Only \code{"xent"} (BinXent: one
#'   classification per feature) is available for now.
#' @param handle_categorical How categorical features with more levels than
#'   \code{n_bins} are binned. Only \code{"top_frequent"}.
#' @param corruption If \code{TRUE}, features are corrupted with values of other
#'   rows before encoding. Default: \code{FALSE}
#' @param corruption_rate Fraction of corrupted features when \code{corruption = TRUE}. Default \code{0.2}.
#' @param encoder_hidden_dim,encoder_layers Width and number of layers of the encoder. Default \code{256}.
#' @param encoder_layers Number of layers of the encoder. Default: \code{2}.
#' @param decoder_layers Number of layers of the decoder. Default: \code{2}.
#' @param learning_rate Learning rate. Default: \code{1e-4}.
#'
#' @returns An object of class \code{latter_binning}.
#'
#'
#' @examples
#' binning()
#' binning(n_bins = 20, corruption = TRUE)
#' @export
binning <- function(n_bins = 10,
                    objective = "xent",  # Only implemented for now
                    handle_categorical = "top_frequent",
                    corruption = FALSE,
                    corruption_rate = 0.2,
                    encoder_hidden_dim = 256,
                    encoder_layers = 2,
                    decoder_layers = 2,
                    learning_rate = 1e-4) {

  check_choice(objective, "objective", "xent")
  check_choice(handle_categorical, "handle_categorical", "top_frequent")
  check_flag(corruption, "corruption")
  check_number(corruption_rate, "corruption_rate", min = 0, max = 1)
  check_number(learning_rate, "learning_rate", min = 0, min_inclusive = FALSE)

  new_latter_method("binning", "Binning", list(
    n_bins = check_count(n_bins, "n_bins", min = 2),
    objective = objective,
    handle_categorical = handle_categorical,
    corruption = corruption,
    corruption_rate = corruption_rate,
    encoder_hidden_dim = check_count(encoder_hidden_dim, "encoder_hidden_dim"),
    encoder_layers = check_count(encoder_layers, "encoder_layers"),
    decoder_layers = check_count(decoder_layers, "decoder_layers"),
    learning_rate = learning_rate
  ))
}



# SUBTAB

#' SubTab configuration
#'
#' Hyperparameters of SubTab (Ucar et al., 2021). SubTab only works with
#' numerical columns: categorical variables must be one-hot encoded first.
#'
#' @param n_views Number of subsets (views) of columns. Default: \code{4}.
#' @param overlap Fraction of the base width shared by neighbouring views,
#'   in [0, 1). Default: \code{0.75}.
#' @param shuffle_columns If \code{TRUE}, columns are permuted once before
#'   splitting them into views. Default: \code{FALSE}.
#' @param contrastive_loss,distance_loss Add the contrastive and the distance
#'   losses to the reconstruction loss. Default: both \code{TRUE}.
#' @param temperature Temperature of the contrastive loss. Default: \code{0.1}.
#' @param noise_type One of \code{"swap_noise"}, \code{"gaussian_noise"},
#'   \code{"zero_out"}, or \code{"none"} to add no noise. Default: \code{"swap_noise"}.
#' @param masking_ratio Probability of adding noise to each value. Default: \code{0.3}.
#' @param noise_level Standard deviation of the Gaussian noise. Default: \code{0.1}.
#' @param noise_on_binary If \code{FALSE} (latter's default), binary columns
#'   (i.e. one-hot dummies) never receive noise. The official code corrupts
#'   every column (\code{TRUE}). Default: \code{FALSE}.
#' @param hidden_dims Widths of the encoder layers. Official: \code{c(784, 784)}
#'   for MNIST; latter uses \code{c(256, 256)}.
#' @param shallow If \code{TRUE}, the encoder has a single hidden layer, as in
#'   the official default. Default: \code{TRUE}.
#' @param dropout Dropout probability. Default: \code{0}.
#' @param learning_rate Learning rate of Adam. Default: \code{0.001}.
#'
#' @returns An object of class \code{latter_subtab}.
#'
#'
#' @examples
#' subtab()
#' subtab(n_views = 3, overlap = 0.5, noise_type = "gaussian_noise")
#' @export
subtab <- function(n_views = 4,
                   overlap = 0.75,
                   shuffle_columns = FALSE,
                   contrastive_loss = TRUE,
                   distance_loss = TRUE,
                   temperature = 0.1,
                   noise_type = c("swap_noise", "gaussian_noise", "zero_out", "none"),
                   masking_ratio = 0.3,
                   noise_level = 0.1,
                   noise_on_binary = FALSE,
                   hidden_dims = c(256, 256),
                   shallow = TRUE,
                   dropout = 0,
                   learning_rate = 1e-3) {

  n_views <- check_count(n_views, "n_views")
  check_number(overlap, "overlap", min = 0, max = 1, max_inclusive = FALSE)
  check_flag(shuffle_columns, "shuffle_columns")
  check_flag(contrastive_loss, "contrastive_loss")
  check_flag(distance_loss, "distance_loss")
  check_number(temperature, "temperature", min = 0, min_inclusive = FALSE)
  noise_type <- noise_type[1]  # The default is the vector of choices: take the first one
  check_choice(noise_type, "noise_type", c("swap_noise", "gaussian_noise", "zero_out", "none"))
  check_number(masking_ratio, "masking_ratio", min = 0, max = 1)
  check_number(noise_level, "noise_level", min = 0)
  check_flag(noise_on_binary, "noise_on_binary")
  check_flag(shallow, "shallow")
  check_number(dropout, "dropout", min = 0, max = 1, max_inclusive = FALSE)
  check_number(learning_rate, "learning_rate", min = 0, min_inclusive = FALSE)

  if (n_views < 2 && (contrastive_loss || distance_loss)) {
    stop("The contrastive and distance losses need 'n_views' >= 2. ",
         "Increase 'n_views' or set both losses to FALSE.", call. = FALSE)
  }

  new_latter_method("subtab", "SubTab", list(
    n_views = n_views,
    overlap = overlap,
    shuffle_columns = shuffle_columns,
    contrastive_loss = contrastive_loss,
    distance_loss = distance_loss,
    temperature = temperature,
    noise_type = noise_type,
    masking_ratio = masking_ratio,
    noise_level = noise_level,
    noise_on_binary = noise_on_binary,
    hidden_dims = check_counts(hidden_dims, "hidden_dims"),
    shallow = shallow,
    dropout = dropout,
    learning_rate = learning_rate
  ))
}


# Print method for the objects with class = latter_method

#' @export
print.latter_method <- function(x, ...) {
  cat("<latter method: ", x$label, ">\n", sep = "")

  values <- vapply(x$params, function(v) paste(format(v), collapse = ", "), character(1))
  width <- max(nchar(names(values)))

  for (i in seq_along(values)) {
    cat("  ", formatC(names(values)[i], width = -width), "  ", values[[i]], "\n", sep = "")
  }

  invisible(x)
}

