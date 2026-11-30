

#' Pretrain a feature extractor with a self-supervised method
#'
#' Trains an encoder with one of the self-supervised methods of the package. The hyperparameters of the method are set with its constructor (\code{\link{scarf}}, \code{\link{vime}},
#' \code{\link{binning}} or \code{\link{subtab}}).
#'
#' @param dataframe_train A \code{data.frame} used to train the model.
#' @param method The self-supervised method. Either a method object, such as \code{scarf(corruption_rate = 0.4)}, or the name of a method (\code{"scarf"}, \code{"vime"}, \code{"binning"}, \code{"subtab"}. Default: \code{scarf()}
#' @param exclude_columns A \code{character} vector of columns that the model must ignore (i.e. target or ID columns). Default: \code{NULL}.
#' @param epochs Number of training epochs. Default: \code{150}.
#' @param batch_size Number of rows per batch. Default: \code{256}.
#' @param validation Proportion of the rows, in [0, 1), held out to compute the validation loss. \code{0} uses every row for training. Default: \code{0}.
#' @param preprocess If \code{TRUE}, numerical columns are normalized with 'recipes' (and, for SubTab, categorical columns are one-hot encoded). Default: \code{TRUE}.
#' @param seed An integer to make the training reproducible. Default: \code{NULL}.
#' @param save_path Path, without extension, where the pretrained bundle is saved as a \code{.pt} file, or \code{NULL} to keep it only in memory. Default: \code{"pretrained"}.
#'
#' @returns The pretrained bundle (a list with the encoder weights, its
#'   hyperparameters and the preprocessing recipe), invisibly.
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
#'   tmp_path <- tempfile()
#'
#'   # SCARF one epoch
#'   fit_extractor(
#'     dataframe_train = df_train,
#'     method = scarf(corruption_rate = 0.4),
#'     exclude_columns = c("user_id", "label"),
#'     epochs = 1,
#'     seed = 1,
#'     save_path = tmp_path
#'   )
#'
#'   # Remove temp file
#'   file.remove(paste0(tmp_path, ".pt"))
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
                          save_path = "pretrained") {

  # Check arguments
  method <- as_latter_method(method)
  epochs <- check_count(epochs, "epochs")
  batch_size <- check_count(batch_size, "batch_size")
  check_number(validation, "validation", min = 0, max = 1, max_inclusive = FALSE)
  check_flag(preprocess, "preprocess")
  check_flag(verbose, "verbose")

  # Set random state
  if (!is.null(seed)) {
    seed <- check_count(seed, "seed", min = 0)
    withr::local_seed(seed)
  }
  torch::local_torch_manual_seed(sample.int(.Machine$integer.max, 1))

  # Train with ssl_fit.
  trained_bundle <- ssl_fit(
    method,
    dataframe_train = dataframe_train,
    exclude_columns = exclude_columns,
    epochs = epochs,
    batch_size = batch_size,
    validation = validation,
    preprocess = preprocess
  )

  # Store locally if needed
  if (!is.null(save_path)) {
    torch::torch_save(trained_bundle, path = paste0(save_path, ".pt"))
    message("Pretrained model saved in ", save_path, ".pt")
  }

  return (invisible(trained_bundle))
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







#' Pretrain a feature extractor with a self-supervised method
#'
#' Trains an encoder with one of the self-supervised methods of the package. The hyperparameters of the method are set with its constructor (\code{\link{scarf}}, \code{\link{vime}},
#' \code{\link{binning}} or \code{\link{subtab}}).
#'
#' @param dataframe_train A \code{data.frame} used to train de model.
#' @param pretraining_type A \code{character} indicating the pretraining objective. Default is \code{"SCARF"}, so that it follows SCARF pretraining. Available options are \code{["SCARF", "VIME", "Binning", "Subtab"]}.
#' @param handle_categorical A \code{character} used during \code{"Binning"} training. It indicates how to manage the categorical features. Available options are \code{["top_frequent"]}
#' @param corruption_during_binning \code{Boolean} used during \code{"Binning"} training. If \code{TRUE}, it corrupts the training dataset by replacing features of each batch with features of other random instances of the same batch.
#' @param exclude_columns A \code{character} of columns that the model should ignore during pretraining (i.e target or ID columns). Default is \code{NULL}.
#' @param create_validation \code{Boolean}. If \code{TRUE}, splits the training data to create a validation set. Default is \code{FALSE}.
#' @param validation_proportion \code{Numeric}. Proportion of data (0 to 1) allocated for validation if \code{create_validation = TRUE}. Default is \code{0.1}.
#' @param batch_size \code{Integer}. Number of samples per batch during training. Default is \code{256}.
#' @param n_epochs \code{Integer}. Number of training epochs. Default is \code{150}.
#' @param save_path \code{String}. Path where the pretrained bundle (.pt) will be saved. Extension ('.pt') should not be included. Default is \code{"SCARF"}, which saves a 'SCARF.pt' file in the current directory.
#' @param preprocess \code{Boolean}. Set if the data need preprocessing steps using 'recipes', such as 'step_normalize' or 'step_dummy'. Default is \code{TRUE}, meaning that this process is automatically done.
#'
#'
#' @returns Invisible \code{NULL}. The function saves a serialized list containing the encoder state dict, hyperparameters, and the preprocessing recipe to \code{save_path}.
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
#'   tmp_path <- tempfile()
#'
#'   # Fit SCARF one epoch
#'   fit_extractor(
#'     dataframe_train = df_train,
#'     pretraining_type = "SCARF",
#'     exclude_columns = c("user_id", "label"),
#'     n_epochs = 1,
#'     save_path = tmp_path,
#'     preprocess = TRUE
#'   )
#'
#'
#'   # Remove temp file
#'   if (file.exists(tmp_path)) file.remove(tmp_path)
#' }
#' }
#'
fit_extractor_REMOVE <- function (
    dataframe_train,
    pretraining_type = "SCARF",
    handle_categorical = "top_frequent",
    corruption_during_binning = FALSE,
    exclude_columns = NULL,
    create_validation = FALSE,
    validation_proportion = 0.1,
    batch_size = 256,
    n_epochs = 150,
    save_path = "pretrained",
    preprocess = TRUE,
    subtab_args = list()  # TODO: check si esto funciona mejor. Ahorra hiperparámetros
) {


  # Go to pretraining_objectives.R
  if (identical(pretraining_type, "SCARF")) {
    # SCARF pretraining
    trained_bundle <- scarf_fit(
      dataframe_train = dataframe_train,
      exclude_columns = exclude_columns,
      create_validation = create_validation,
      validation_proportion = validation_proportion,
      batch_size = batch_size,
      n_epochs = n_epochs,
      preprocess = preprocess
    )
  } else if (identical(pretraining_type, "VIME")) {
    # VIME pretraining
    trained_bundle <- vime_fit(
      dataframe_train = dataframe_train,
      exclude_columns = exclude_columns,
      create_validation = create_validation,
      validation_proportion = validation_proportion,
      batch_size = batch_size,
      n_epochs = n_epochs,
      preprocess = preprocess
    )


  } else if (identical(pretraining_type, "Binning")) {
    # Bimming as a pretext task pretraining
    trained_bundle <- binning_fit(
      dataframe_train = dataframe_train,
      handle_categorical = handle_categorical,
      corruption_during_binning = corruption_during_binning,
      exclude_columns = exclude_columns,
      create_validation = create_validation,
      validation_proportion = validation_proportion,
      batch_size = batch_size,
      n_epochs = n_epochs,
      preprocess = preprocess
    )

  } else if (identical(pretraining_type, "Subtab")) {

    check_subtab_args(subtab_args)

    # Subtab pretraining
    trained_bundle <- do.call(subtab_fit, c(
      list(
        dataframe_train = dataframe_train,
        exclude_columns = exclude_columns,
        create_validation = create_validation,
        validation_proportion = validation_proportion,
        batch_size = batch_size,
        n_epochs = n_epochs,
        preprocess = preprocess
      ),
      subtab_args
    ))
  } else {
    stop("The selected 'pretraining_type' is not supported. Please select one of the available options: 'SCARF', 'VIME', 'Binning', 'Subtab'")
  }

  print("Fit_extractor (subtab, ending)")

  # Store the pretrained model locally or in RAM memory

  # If save_path is not null, save model locally (it will be NULL when using it as a recipe, when stored in RAM)
  if (!is.null(save_path)){
    torch::torch_save(trained_bundle, path = paste0(save_path, ".pt"))
    message("Pretrained model saved in ", save_path, ".pt")
  }

  # Return invisible for the recipe prep and bake
  return(invisible(trained_bundle))


}

