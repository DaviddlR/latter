


# Exclude_columns is no longer needed as the columns that were processed during training are stored in predict > extractor$input_columns
# want_label and label_column are removed. The user can get it itself
prepare_new_data = function(x, trained_recipe, categorical_metadata) {

  # If preprocessed was done during training, it is also made here
  if (!is.null(trained_recipe)) {
    x <- recipes::bake(trained_recipe, new_data = x)
  }

  # Categorical columns to integers, with the levels of the training data
  x <- encode_categorical_data(x, metadata = categorical_metadata)$data_processed

  as.matrix(x)
}



#' Prepare data for SCARF and VIME pretraining
#'
#' @param dataframe_train Train dataframe
#' @param exclude_columns Columns that the pretraining model should avoid (i.e target or ID columns)
#' @param create_validation Indicate whether a validation set should be created
#' @param validation_proportion Proportion of the training samples that will be used to create the validation set, if required.
#' @param preprocess \code{Boolean}. Set if the data need preprocessing steps using 'recipes', such as 'step_normalize' or 'step_dummy'. Default is \code{TRUE}, meaning that this process is automatically done.
#'
#' @returns Preprocessed train dataset (and validation set if required) and the recipes::recipe used for preprocessing
#' @noRd
prepare_data = function(
    dataframe_train,
    exclude_columns = NULL,
    create_validation = FALSE,
    validation_proportion = 0.1,
    preprocess = FALSE,
    one_hot = FALSE
) {

  df_train_data <- as.data.frame(dataframe_train)

  # Remove unneeded columns
  x_train_orig <- df_train_data[, !(names(df_train_data) %in% exclude_columns), drop=FALSE]

  # Validation set
  if(create_validation){
    after_validation <- create_validation_set(x_train_orig, validation_proportion)

    x_train <- after_validation$x_tr
    x_val <- after_validation$x_val

  } else {
    x_train <- x_train_orig
    x_val <- NULL
  }

  optimized_recipe = NULL

  # print("cat")
  # print(cat_cols)
  # print("num")
  # print(num_cols)

  # Preprocessing with recipes
  if (preprocess) {
    # We are not inside a recipe workflow, so we prep and bake required preprocessing steps
    # Standard scaler + transform categorical values to integer
    rec <- recipes::recipe(~ ., data=x_train)

    # Could I normalize without step_normalize and avoid recipes ??
    rec <- recipes::step_novel(rec, recipes::all_nominal_predictors(), new_level = "unknown") |>  # New categorical levels (should not be used)
      recipes::step_normalize(recipes::all_numeric_predictors())  # Standard normalization
    # recipes::step_integer(recipes::all_nominal_predictors(), zero_based = FALSE)
    # recipes::step_dummy(recipes::all_nominal_predictors(), one_hot = TRUE)  # One-hot encoding

    if (one_hot) {
      rec <- recipes::step_dummy(rec, recipes::all_nominal_predictors(), one_hot = TRUE) |>
        recipes::step_zv(recipes::all_predictors())
    }




    # Fit recipe to training set
    trained_recipe <- recipes::prep(rec, training = x_train)

    # Apply preprocessing to train and create matrix
    x_train_processed <- recipes::bake(trained_recipe, new_data = x_train)

    # Use private function to transform categorical data into integers
    info_categorical <- encode_categorical_data(x_train_processed)
    x_train_processed <- info_categorical$data_processed
    metadata_for_cat <- info_categorical$metadata_for_cat

    x_train <- as.matrix(x_train_processed)



    # Bake validation set (if exists)
    if(create_validation){
      x_val_processed <- recipes::bake(trained_recipe, new_data = x_val)
      info_categorical_val <- encode_categorical_data(x_val_processed, metadata_for_cat)  # do not create new metadata
      x_val_processed <- info_categorical_val$data_processed

      x_val <- as.matrix(x_val_processed)
    }

    # print("Train set: ")
    # print(dim(x_train))
    # if(create_validation){
    #   print("Validation set: ")
    #   print(dim(x_val))
    # }

    # Optimize recipe by removing unnecessary data (butcher package)
    optimized_recipe <- butcher::butcher(trained_recipe)


  } else {

    # Use private function to transform categorical data into integers
    info_categorical <- encode_categorical_data(x_train)
    x_train <- info_categorical$data_processed
    metadata_for_cat <- info_categorical$metadata_for_cat

    x_train <- as.matrix(x_train)

    if (create_validation){
      info_categorical_val <- encode_categorical_data(x_val, metadata_for_cat)
      x_val <- info_categorical_val$data_processed

      x_val <- as.matrix(x_val)
    }
  }


  return (list("train_set" = x_train,
               "val_set" = x_val,
               "recipe" = optimized_recipe,
               "metadata_for_cat" = metadata_for_cat))

}














