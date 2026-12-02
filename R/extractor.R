# The pretrained feature extractor
#
# fit_extractor() returns a 'latter_extractor' object. It keeps everything that is needed
# to apply the encoder to new data (the method, the encoder weights, the preprocessing
# recipe and the metadata of the columns).
#
# The weights are stored with torch_serialize()


#' Internal constructor of the extractor
#'
#' @param method The \code{latter_method} object used to train.
#' @param encoder The trained encoder (\code{nn_module}). Only its weights are kept.
#' @param encoder_hparams Named list with the arguments needed to rebuild the encoder.
#' @param recipe Prepped preprocessing recipe, or \code{NULL} if \code{preprocess = FALSE} during fit_extractor.
#' @param metadata_for_cat Metadata of the categorical columns (output of \code{encode_categorical_data()}).
#' @param input_columns Names of the columns used to train.
#' @param training Named list with information about the training (rows, epochs, ...).
#' @param subtab \code{NULL}, or for SubTab a list with \code{view_indices}, \code{aggregation} and \code{column_names}.
#'
#' @returns An object of class \code{latter_extractor}.
#' @noRd
new_latter_extractor <- function(method,
                                 encoder,
                                 encoder_hparams,
                                 recipe,
                                 metadata_for_cat,
                                 input_columns,
                                 training = list(),
                                 subtab = NULL) {

  # Create the extractor as an structure with class "latter_extractor"
  state_dict <- lapply(encoder$state_dict(), function(t) t$detach()$cpu())

  extractor <- structure(
    list(
      method = method,
      encoder_hparams = encoder_hparams,
      weights = torch::torch_serialize(state_dict),
      n_weights = sum(vapply(state_dict, function(t) t$numel(), numeric(1))),
      latent_dim = NA_integer_,
      recipe = recipe,
      metadata_for_cat = metadata_for_cat,
      input_columns = input_columns,
      subtab = subtab,
      training = training,
      latter_version = as.character(utils::packageVersion("latter"))
    ),
    class = "latter_extractor"
  )

  extractor$latent_dim <- extractor_latent_dim(extractor)

  # Return the extractor
  return (extractor)

}





#' Rebuild the encoder of an extractor
#'
#' Creates the network with the stored hyperparameters and loads the trained weights.
#'
#' @param x A \code{latter_extractor}.
#'
#' @returns The encoder (\code{nn_module}) in eval mode, on the CPU.
#' @noRd
extractor_encoder <- function(x) {

  # Takes hyperparameters
  hp <- x$encoder_hparams

  # Select the proper encoder
  encoder <- switch(
    x$method$name,
    scarf = scarf_encoder(num_cont = hp$num_cont, cat_dims = hp$cat_dims, hidden_dim = hp$hidden_dim,
                          num_hidden = hp$num_hidden, dropout = hp$dropout),
    vime = vime_encoder(num_cont = hp$num_cont, cat_dims = hp$cat_dims),
    binning = binning_encoder(num_cont = hp$num_cont, cat_dims = hp$cat_dims, hidden_dim = hp$hidden_dim,
                              num_hidden = hp$num_hidden),
    subtab = subtab_encoder(num_cont = hp$num_cont, hidden_dims = hp$hidden_dims, shallow = hp$shallow,
                            dropout = hp$dropout),
    stop("Unknown method '", x$method$name, "' in the extractor.", call. = FALSE)
  )

  # Load weights
  encoder$load_state_dict(torch::torch_load(x$weights))
  encoder$eval()

  # Return encoder
  return (encoder)



}


#' Save and load a pretrained extractor
#'
#' \code{save_extractor()} writes an extractor to a file with \code{\link[base]{saveRDS}}, and \code{load_extractor()}
#' reads it back. The weights are stored as plain R data, so \code{saveRDS()} and \code{readRDS()} also work directly,
#' and a prepped recipe with \code{\link{step_extract_latent}} can be saved like any other recipe.
#'
#' @param object A \code{latter_extractor}, the output of \code{\link{fit_extractor}}.
#' @param path Path of the file. The usual extension is \code{.rds}.
#'
#' @returns \code{save_extractor()} returns \code{path}, invisibly. \code{load_extractor()} returns the \code{latter_extractor}.
#' @export
#'
#' @examples
#' \donttest{
#' if (torch::torch_is_installed()) {
#'
#'   df <- data.frame(
#'     age = rnorm(100, mean = 35, sd = 10),
#'     income = runif(100, 15000, 75000),
#'     risk_profile = factor(sample(c("Low", "Medium", "High"), 100, replace = TRUE))
#'   )
#'
#'   extractor <- fit_extractor(df, method = scarf(), epochs = 1, seed = 1)
#'
#'   path <- tempfile(fileext = ".rds")
#'   save_extractor(extractor, path)
#'
#'   extractor2 <- load_extractor(path)
#'   extractor2
#'
#'   unlink(path)
#' }
#' }
save_extractor <- function(object, path) {

  if (!inherits(object, "latter_extractor")) {
    stop("'object' must be the output of fit_extractor().", call. = FALSE)
  }
  if (!is.character(path) || length(path) != 1 || is.na(path) || !nzchar(path)) {
    stop("'path' must be a single file path.", call. = FALSE)
  }

  saveRDS(object, file = path)

  return (invisible(path))
}



#' @rdname save_extractor
#' @export
load_extractor <- function(path) {

  if (!is.character(path) || length(path) != 1 || is.na(path) || !nzchar(path)) {
    stop("'path' must be a single file path.", call. = FALSE)
  }
  if (!file.exists(path)) {
    stop("The file '", path, "' does not exist.", call. = FALSE)
  }

  object <- tryCatch(
    readRDS(path),
    error = function(e) {
      stop("'", path, "' could not be read with readRDS(). Save it first with save_extractor()", call. = FALSE)
    }
  )

  if (!inherits(object, "latter_extractor")) {
    stop("'", path, "' does not contain a latter extractor.", call. = FALSE)
  }

  return (object)
}







# UTILS

#' Size of the latent representation of an extractor
#'
#' @param x A \code{latter_extractor}.
#' @returns An integer.
#' @noRd
extractor_latent_dim <- function(x) {

  hp <- x$encoder_hparams
  encoder <- extractor_encoder(x)

  # Width of the input of the encoder (num_cont + num_cat = length(cat_dims))
  n_input <- hp$num_cont + length(hp$cat_dims)

  # A forward through the encoder
  z <- torch::with_no_grad(encoder(torch::torch_ones(1, n_input)))

  as.integer(z$size(2))
}


#' Check that an object is a \code{latter_extractor}, or load it from a file
#'
#' @param x A \code{latter_extractor} or the path of a file saved with \code{save_extractor()}.
#' @param arg Name of the argument, for the error message.
#' @returns A \code{latter_extractor}.
#' @noRd
as_extractor <- function(x, arg = "pretrained_model") {

  if (inherits(x, "latter_extractor")) {
    return (x)
  }

  if (is.character(x) && length(x) == 1) {
    return(load_extractor(x))
  }

  stop("'", arg, "' must be the output of fit_extractor() or the path of a file saved with save_extractor().",
       call. = FALSE)
}





#' @export
print.latter_extractor <- function(x, ...) {

  n_cols <- length(x$input_columns)
  shown <- utils::head(x$input_columns, 5)
  more <- if (n_cols > 5) paste0(", ... (", n_cols - 5, " more)") else ""

  cat("<latter_extractor> ", x$method$label, "\n", sep = "")
  cat("  Input columns:     ", n_cols, " (", paste(shown, collapse = ", "), more, ")\n", sep = "")
  cat("  Latent dimension:  ", x$latent_dim, "\n", sep = "")

  tr <- x$training
  if (!is.null(tr$epochs)) {
    cat("  Training:          ", tr$n_rows, " rows, ", tr$epochs, " epochs, batch size ", tr$batch_size, "\n", sep = "")
  }

  cat("  Preprocessing:     ", if (is.null(x$recipe)) "none" else "recipe", "\n", sep = "")
  cat("Use summary() to see the hyperparameters.\n")

  invisible(x)
}



#' Summary of a pretrained extractor
#'
#' @param object A \code{latter_extractor}, the output of \code{\link{fit_extractor}}.
#' @param ... Not used.
#'
#' @returns A list of class \code{summary.latter_extractor} with the method, its
#'   hyperparameters, the input columns, the latent dimension, the number of
#'   weights of the encoder and the training settings.
#' @export
summary.latter_extractor <- function(object, ...) {

  structure(
    list(
      method = object$method,
      input_columns = object$input_columns,
      latent_dim = object$latent_dim,
      n_weights = object$n_weights,
      training = object$training,
      preprocess = !is.null(object$recipe),
      latter_version = object$latter_version
    ),
    class = "summary.latter_extractor"
  )
}

