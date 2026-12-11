

#' Extract latent features using Self-Supervised Learning methods
#'
#' @details
#' The step trains the selected SSL method on the columns chosen in \code{...} during \code{prep()} and replaces them with the latent representation during \code{bake()}. Categorical columns are handled internally, \strong{except with \code{"SubTab"}}, which only accepts numerical columns: one-hot encode the categorical variables beforehand with \code{recipes::step_dummy(one_hot = TRUE)}, placed AFTER \code{step_normalize()} so the dummies stay 0/1 (and, optionally, \code{recipes::step_zv()} to remove constant dummies). Numerical columns are \strong{not} scaled by this step, so normalize them beforehand (e.g. \code{recipes::step_normalize()}) and impute missing values, as the selected columns cannot have missing values.
#'
#'
#' @param recipe A recipe object. The step will be added to the sequence of
#' operations for this recipe
#' @param ... One or more selector expressions to choose which variables will be
#'  used to train the SSL model and extract features
#' @param role A character string specifying the role of the newly generated
#' variables. Defaults to \code{"predictor"}.
#' @param trained A logical to indicate if the quantities for preprocessing have
#'   been estimated.
#' @param method The self-supervised method: a method object, such as \code{scarf()} or \code{subtab(n_views = 3)}, or its name (\code{"scarf"}, \code{"vime"}, \code{"binning"}, \code{"subtab"}). Default: \code{scarf()}.
#' @param epochs,batch_size,validation,seed Training arguments, as in \code{\link{fit_extractor}}.
#' @param batch_size_inference An integer specifying the batch size during the inference or transformation phase (\code{bake}). Default is \code{32}.
#' @param device Where the network runs in \code{prep()} and \code{bake()}. \code{"auto"}, \code{"cpu"} or \code{"cuda"}. Default: \code{"auto"}.
#' @param prefix Prefix of the names of the new columns, as in \code{\link{predict.latter_extractor}}. Use different prefixes if the recipe has more than one \code{step_extract_latent()}. Default: \code{"extracted_dim_"}.
#' @param pretrained_model The \code{latter_extractor} trained by \code{prep()}.
#' @param columns Columns to be processed. Should not be modified. Default is \code{NULL}.
#' @param skip A logical. Should the step be skipped when the recipe is baked by \code{bake()}? Defaults to \code{FALSE} so that the transformation is applied to both training and test sets.
#' @param id A character string that is unique to this step to identify it.
#'
#'
#' @returns An updated recipe object with the class \code{step_extract_latent} added to the sequence of operations.
#' @export
#'
#' @examples
#' \donttest{
#' library(recipes)
#' if (torch::torch_is_installed()) {
#'
#' # Mixed numerical / categorical data with a binary outcome
#' df <- data.frame(
#'   age          = rnorm(120, mean = 35, sd = 10),
#'   income       = runif(120, 15000, 75000),
#'   risk_profile = factor(sample(c("Low", "Medium", "High"), 120, replace = TRUE)),
#'   churn        = factor(sample(c("yes", "no"), 120, replace = TRUE))
#' )
#' train <- df[1:90, ]
#' test  <- df[91:120, ]
#'
#' rec <- recipe(churn ~ ., data = train) |>
#'   step_normalize(all_numeric_predictors()) |>
#'   step_extract_latent(
#'     all_predictors(),
#'     method = scarf(),
#'     epochs = 1,
#'     batch_size = 32
#'   )
#'
#' # Pretrain on the training set only
#' trained <- prep(rec, training = train)
#'
#' # Apply the trained encoder to new data
#' train_latent <- bake(trained, new_data = NULL)
#' test_latent  <- bake(trained, new_data = test)
#'
#' dim(test_latent)            # outcome + latent dimensions
#' head(names(test_latent))    # "churn" "extracted_dim_1" ...
#'
#' }
#' }
step_extract_latent <- function(
  recipe,
  ...,
  role = "predictor",
  trained = FALSE,
  method = scarf(),
  epochs = 150,
  batch_size = 256,
  validation = 0,
  seed = NULL,
  batch_size_inference = 32,
  device = "auto",
  prefix = "extracted_dim_",
  pretrained_model = NULL,  # Pretrained model to extract features after prep
  columns = NULL,  # Columns to be processed
  skip = FALSE,  # Skip and ID last arguments
  id = recipes::rand_id("extract_latent")


  ) {

    # Check method
    method <- as_latter_method(method)
    check_choice(device, "device", c("auto", "cpu", "cuda"))
    check_string(prefix, "prefix")

    # Add step
    recipes::add_step(
      recipe,
      step_extract_latent_new(
        subclass = "extract_latent",
        terms = rlang::enquos(...),
        role = role,
        trained = trained,
        method = method,
        epochs = epochs,
        batch_size = batch_size,
        validation = validation,
        seed = seed,
        batch_size_inference = batch_size_inference,
        device = device,
        prefix = prefix,
        pretrained_model = pretrained_model,  # Pretrained model to extract features after prep (should be NULL at this point)
        columns = NULL,  # Columns to be processed. It is defined in the recipe itself
        skip = skip,  # Skip and ID last arguments
        id = id
      )
    )
  }





# Constructor
step_extract_latent_new <- function(subclass,
                                    terms,
                                    role,
                                    trained,
                                    method,
                                    epochs,
                                    batch_size,
                                    validation,
                                    seed,
                                    batch_size_inference,
                                    device,
                                    prefix,
                                    pretrained_model,
                                    columns,
                                    skip,
                                    id) {
  recipes::step(
    subclass = subclass,
    terms = terms,
    role = role,
    trained = trained,
    method = method,
    epochs = epochs,
    batch_size = batch_size,
    validation = validation,
    seed = seed,
    batch_size_inference = batch_size_inference,
    device = device,
    prefix = prefix,
    pretrained_model = pretrained_model,
    columns = columns,
    skip = skip,
    id = id
  )
}









#' @importFrom recipes prep
#' @export
prep.step_extract_latent <- function(x, training, info = NULL, ...) {

  col_names <- recipes::recipes_eval_select(x$terms, training, info)  # Select columns that the user listed
  training_data <- as.data.frame(training[, col_names])

  # Prep logic. Adjust to new data (training)
  pretrained_model <- fit_extractor(
    dataframe_train = training_data,
    method = x$method,
    exclude_columns = NULL,  # Force NULL. The user filter the columns with recipes
    epochs = x$epochs,
    batch_size = x$batch_size,
    validation = x$validation,
    preprocess = FALSE,  # FALSE so that it does not apply other preprocessing recipes. it assumes that the user does this.
    seed = x$seed,
    device = x$device
  )


  # Use the constructor function to return the updated object.
  step_extract_latent_new(
    subclass = "extract_latent",
    terms = x$terms,
    role = x$role,
    trained = TRUE,  # As prep is completed, we set trained to TRUE
    method = x$method,
    epochs = x$epochs,
    batch_size = x$batch_size,
    validation = x$validation,
    seed = x$seed,
    batch_size_inference = x$batch_size_inference,
    device = x$device,
    prefix = x$prefix,
    pretrained_model = pretrained_model,  # Store the pretrained model
    columns = col_names,
    skip = x$skip,
    id = x$id
  )

}





#' @importFrom recipes bake
#' @export
bake.step_extract_latent <- function(object, new_data, ...) {

  col_names <- object$columns  # Select columns that the user listed
  #data_to_extract <- as.data.frame(new_data[, col_names], drop = FALSE)

  # Bake logic. Apply the pretrained model to new data
  features <- predict(
    object = object$pretrained_model,
    new_data = new_data,
    batch_size = object$batch_size_inference,
    device = if (is.null(object$device)) "auto" else object$device,
    prefix = if (is.null(object$prefix)) "extracted_dim_" else object$prefix
  )



  # extracted_data <- extract_features(
  #   dataframe = data_to_extract,
  #   pretrained_model = object$pretrained_model,
  #   exclude_columns = NULL,
  #   want_labels = FALSE,
  #   label_column = NULL,
  #   batch_size = object$batch_size_inference,
  #   preprocess = FALSE
  # )


  remaining_data <- new_data[, !(names(new_data) %in% col_names), drop = FALSE]  # Not processed data

  # Error if a new column has the name of a column that is kept (two steps with the same prefix)
  recipes::check_name(features, remaining_data, object, newname = names(features))

  return(tibble::as_tibble(cbind(remaining_data, features)))



}






# Three additional methods: print, tidy y require_pkgs


# Custom print method for step_extract_latent
#' @importFrom recipes print_step
#' @export
print.step_extract_latent <- function(x, width = max(20, options()$width - 30), ...) {

  title <- paste0("Latent feature extraction with ", x$method$label)

  recipes::print_step(
    tr_obj = x$columns,  # Names after prep:
    untr_obj = x$terms,  # Names before prep
    trained = x$trained,  # Has it been prepped?
    title = title,  # What does this step do?
    width = width  # An estimate of how many characters to print on a line:
  )

  invisible(x)

}


# Tidy. Which columns have been or will be affected
#' @importFrom generics tidy
#' @export
tidy.step_extract_latent <- function(x, ...) {
  if (x$trained) {
    res <- tibble::tibble(
      terms = x$columns,
    )
  } else {
    res <- tibble::tibble(
      terms = recipes::sel2char(x$terms)
    )
  }

  res$id <- x$id
  res
}



# TODO
# Required packages
#' @importFrom recipes required_pkgs
#' @export
required_pkgs.step_extract_latent <- function(x, ...) {
  c("latter", "torch")
}




