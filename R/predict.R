





#' Get the latent representation of new data
#'
#' Applies a pretrained extractor to new data. The preprocessing of the training is applied automatically.
#'
#' @param object A \code{latter_extractor}, the output of \code{\link{fit_extractor}} or \code{\link{load_extractor}}.
#' @param new_data A \code{data.frame} with, at least, the columns used to train the extractor. Other columns, such as the target or an ID, are ignored, and the order of the columns does not matter. The columns used by the extractor cannot have missing (\code{NA}) or infinite values.
#' @param batch_size Number of rows per batch. Default: \code{256}.
#' @param device Where the encoder runs. Available values are \code{"auto"} (a CUDA GPU if available, otherwise the CPU), \code{"cpu"} or \code{"cuda"}. Default: \code{"auto"}.
#' @param prefix Prefix of the names of new columns. They are named \code{prefix} followed by the number of the dimension. Default: \code{"extracted_dim_"}.
#' @param ... Not used
#'
#' @returns A \code{tibble} with one row per row of \code{new_data}, in the same order, and one column per latent dimension.
#' @importFrom stats predict
#' @export
#'
#' @examples
#' \donttest{
#' if (torch::torch_is_installed()) {
#'
#'   df <- data.frame(
#'     user_id = 1:120,
#'     age = rnorm(120, mean = 35, sd = 10),
#'     income = runif(120, 15000, 75000),
#'     risk_profile = factor(sample(c("Low", "Medium", "High"), 120, replace = TRUE)),
#'     cancellation = sample(0:1, 120, replace = TRUE)
#'   )
#'
#'   extractor <- fit_extractor(
#'     df,
#'     method = scarf(encoder_hidden_dim = 32),
#'     exclude_columns = c("user_id", "cancellation"),
#'     epochs = 1,
#'     seed = 1
#'   )
#'
#'   # 'user_id' and 'cancellation' are ignored automatically
#'   latent <- predict(extractor, df, prefix = "scarf_")
#'   dim(latent)
#'
#'   # Keep the target next to the representation
#'   train_set <- cbind(cancellation = df$cancellation, latent)
#' }
#' }
predict.latter_extractor <- function(
    object,
    new_data,
    batch_size = 256,
    device = "auto",
    prefix = "extracted_dim_",
    ...
    ) {

  # Check if the data is a dataframe
  if (!is.data.frame(new_data)) {
    stop("'new_data' must be a data.frame.", call. = FALSE)
  }

  # Check batch size and device
  batch_size <- check_count(batch_size, "batch_size")
  device <- resolve_device(device)
  check_string(prefix, "prefix")

  # Columns of the training. Extra columns are dropped and the order is the one of the training
  missing_columns <- setdiff(object$input_columns, names(new_data))

  if (length(missing_columns) > 0) {
    stop("'new_data' does not have these columns used to train the extractor: ",
         paste(missing_columns, collapse = ", "), ".", call. = FALSE)
  }


  x <- as.data.frame(new_data)[, object$input_columns, drop = FALSE]
  check_no_missing(x)

  if (nrow(x) == 0) {
    empty <- matrix(numeric(0), nrow = 0, ncol = object$latent_dim,
                    dimnames = list(NULL, paste0(prefix, seq_len(object$latent_dim))))
    return(tibble::as_tibble(empty))
  }

  # Same preprocessing as in the training
  x <- prepare_new_data(x, trained_recipe = object$recipe, categorical_metadata = object$metadata_for_cat)

  # SubTab crops the data into views, which are defined by the position of the columns. After the
  # one-hot encoding, the columns must be exactly the ones used in pretraining, in the same order
  is_subtab <- !is.null(object$subtab)

  if (is_subtab && !identical(colnames(x), object$subtab$column_names)) {
    missing_columns <- setdiff(object$subtab$column_names, colnames(x))
    extra_columns <- setdiff(colnames(x), object$subtab$column_names)

    stop("The columns of the data are not the ones used to train this SubTab model. ",
         if (length(missing_columns) > 0) paste0("Missing: ", paste(missing_columns, collapse = ", "), ". ") else "",
         if (length(extra_columns) > 0) paste0("Not expected: ", paste(extra_columns, collapse = ", "), ". ") else "",
         "If the categorical variables are one-hot encoded, check that the dummies are the same as in training.",
         call. = FALSE)
  }


  # Encoder
  encoder <- extractor_encoder(object)
  encoder$to(device = device)

  dataloader <- torch::dataloader(create_tensor_dataset(x), batch_size = batch_size, shuffle = FALSE)

  features_list <- list()

  torch::with_no_grad({
    coro::loop(
      for (batch in dataloader) {

        x_batch <- batch[[1]]$to(device = device)

        # SubTab: crop the views, encode each one and aggregate them. Others: the whole row
        batch_latent <- if (is_subtab) {
          subtab_extract_latent(
            encoder = encoder,
            x_batch = x_batch,
            view_indices = object$subtab$view_indices,
            aggregation = object$subtab$aggregation
          )
        } else {
          encoder(x_batch)
        }

        features_list[[length(features_list) + 1]] <- batch_latent$cpu()
      }
    )
  })

  features <- as.matrix(torch::torch_cat(features_list, dim = 1))
  colnames(features) <- paste0(prefix, seq_len(ncol(features)))

  return (tibble::as_tibble(features))
}









#' Latent representation of a batch with Subtab
#'
#' The batch is cropped into the views stored at pretraining, every view goes through the (shared) encoder and the representations of the views of each sample are combined.
#'
#' @param encoder A trained \code{subtab_encoder} (in eval mode).
#' @param x_batch A \code{torch_tensor} with the preprocessed batch. The columns must be the ones used in pretraining, in the same order.
#' @param view_indices Indexes of the columns of each view, [n_views, view_width] (stored in the extractor).
#' @param aggregation \code{Character}. How the views are combined. Only \code{"mean"} is available.
#'
#' @returns A \code{torch_tensor} [B, latent size].
#' @noRd
subtab_extract_latent <- function(encoder, x_batch, view_indices, aggregation = "mean") {

  if (!identical(aggregation, "mean")) {
    stop("Only aggregation = 'mean' is available, but the bundle has '", aggregation, "'", call. = FALSE)
  }

  n_views <- nrow(view_indices)
  batch_size <- x_batch$size(1)

  views <- subtab_crop_views(x_batch, view_indices)  # [n_views * B, view_width]
  z <- encoder(views)                                # [n_views * B, latent size]

  # [n_views * B, h] -> [n_views, B, h] -> mean over the views -> [B, h]
  torch::torch_mean(z$reshape(c(n_views, batch_size, -1)), dim = 1)
}

