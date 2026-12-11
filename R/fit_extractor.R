

#' Pretrain a feature extractor with a self-supervised method
#'
#' Trains an encoder with one of the self-supervised methods of the package. The hyperparameters of the method are set with its constructor (\code{\link{scarf}}, \code{\link{vime}},
#' \code{\link{binning}} or \code{\link{subtab}}).
#'
#' @param dataframe_train A \code{data.frame} used to train the model. The columns that are used cannot have missing (\code{NA}) or infinite values.
#' @param method The self-supervised method. Either a method object, such as \code{scarf(corruption_rate = 0.4)}, or the name of a method (\code{"scarf"}, \code{"vime"}, \code{"binning"}, \code{"subtab"}. Default: \code{scarf()}
#' @param exclude_columns A \code{character} vector of columns that the model must ignore (i.e. target or ID columns). They must be columns of \code{dataframe_train}. Default: \code{NULL}.
#' @param epochs Number of training epochs. Default: \code{150}.
#' @param batch_size Number of rows per batch. Default: \code{256}.
#' @param validation Proportion of the rows, in [0, 1), held out to compute the validation loss. \code{0} uses every row for training. Default: \code{0}.
#' @param preprocess If \code{TRUE}, numerical columns are normalized with 'recipes' (and, for SubTab, categorical columns are one-hot encoded). Default: \code{TRUE}.
#' @param seed An integer to make the training reproducible. Default: \code{NULL}.
#' @param device Where the network is trained: \code{"auto"} (a CUDA GPU if available, otherwise the CPU), \code{"cpu"} or \code{"cuda"}. Default: \code{"auto"}.
#'
#' @returns A \code{latter_extractor} object with the trained encoder, the preprocessing recipe and information about the training. Use it with \code{predict()}
#' @export
#'
#' @examples
#' \donttest{
#' if (torch::torch_is_installed()) {
#'
#'   # Create dummy dataset
#'   df_train <- data.frame(
#'     user_id = 1:120,
#'     age = rnorm(120, mean = 35, sd = 10),
#'     income = runif(120, 15000, 75000),
#'     risk_profile = factor(sample(c("Low", "Medium", "High"),
#'       120,
#'       replace = TRUE)),
#'     label = sample(0:1, 120, replace = TRUE)
#'   )
#'
#'
#'   # SCARF one epoch
#'   extractor <- fit_extractor(
#'     dataframe_train = df_train,
#'     method = scarf(corruption_rate = 0.4),
#'     exclude_columns = c("user_id", "label"),
#'     epochs = 1,
#'     seed = 1
#'   )
#'
#'   extractor
#' }
#' }
fit_extractor <- function(dataframe_train,
                          method = scarf(),
                          exclude_columns = NULL,
                          epochs = 150,
                          batch_size = 256,
                          validation = 0,
                          preprocess = TRUE,
                          seed = NULL,
                          device = "auto") {

  # Check arguments
  check_training_data(dataframe_train, exclude_columns)
  method <- as_latter_method(method)
  epochs <- check_count(epochs, "epochs")
  batch_size <- check_count(batch_size, "batch_size")
  check_number(validation, "validation", min = 0, max = 1, max_inclusive = FALSE)
  check_flag(preprocess, "preprocess")
  device <- resolve_device(device)

  # Set random state
  if (!is.null(seed)) {
    seed <- check_count(seed, "seed", min = 0)
    withr::local_seed(seed)
  }
  torch::local_torch_manual_seed(sample.int(.Machine$integer.max, 1))

  # Train with ssl_fit.
  extractor <- ssl_fit(
    method,
    dataframe_train = dataframe_train,
    exclude_columns = exclude_columns,
    epochs = epochs,
    batch_size = batch_size,
    validation = validation,
    preprocess = preprocess,
    device = device
  )

  extractor$training$seed <- seed

  return (extractor)
}




# A generic is a function whose body is UseMethod("name").
# When it is called, it looks at the class of its first argument and calls the method name.class
# In this case, ssl_fit is the name, which can be found at pretraining_objectives.R.
# Method is a latter_method object. UseMethod will check its class (latter_method and latter_scarf/latter_vime/... (check ssl_methods))
# and will call the method name.class, which will be ssl_fit.latter_scarf (check pretraining_objectives.R)

#' Train a method
#'
#' One method per class of \code{latter_method}. They are in
#' pretraining_objectives.R.
#'
#' @param method A \code{latter_method} object.
#' @param ... Common training arguments, see \code{fit_extractor()}.
#' @noRd
ssl_fit <- function(method, ...) {
  UseMethod("ssl_fit")
}



