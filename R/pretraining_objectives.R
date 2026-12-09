




############ SUBTAB PRETRAINING ############
#' Train an encoder following the 'SubTab' objective
#'
#' @param method A \code{latter_subtab} object, created with \code{subtab()}.
#' @param dataframe_train A \code{data.frame} used to train the model.
#' @param exclude_columns,epochs,batch_size,validation,preprocess Training arguments. See \code{fit_extractor()}.
#' @param device \code{"cpu"} or \code{"cuda"}. See "resolve_device()"
#' @param ... Not used.
#'
#' @returns A trained "latter_extractor" with parameters needed to extract features using the \code{Subtab} algorithm.
#' @exportS3Method
#' @noRd
ssl_fit.latter_subtab <- function(method,
                                  dataframe_train,
                                  exclude_columns,
                                  epochs,
                                  batch_size,
                                  validation,
                                  preprocess,
                                  device = "cpu",
                                  ...) {


  # Read hyperparameters (check fit_extractor.R)
  p <- method$params

  # Load and preprocess data
  preprocessed_datasets <- prepare_data(
    dataframe_train,
    exclude_columns = exclude_columns,
    create_validation = validation > 0,
    validation_proportion = validation,
    preprocess = preprocess,
    one_hot = TRUE  # OHE for subtab
  )

  x_train <- preprocessed_datasets$train_set
  x_val <- preprocessed_datasets$val_set  # May be null
  recipe <- preprocessed_datasets$recipe  # May be null
  metadata_for_cat <- preprocessed_datasets$metadata_for_cat

  if (length(metadata_for_cat$cat_cols) > 0) {
    stop("subtab_fit: SubTab only accepts numerical columns, but these are categorical: ", paste(metadata_for_cat$cat_cols, collapse = ", "),
         ". One-hot encode them first, e.g. recipes::step_dummy(all_nominal_predictors(), one_hot = TRUE) AFTER step_normalize(), ",
         "or use preprocess = TRUE.")
  }

  # Get additional parameters
  d <- ncol(x_train)  # Total number of columns (after one-hot encoding)
  column_names <- colnames(x_train)

  # Get subtab views
  views <- make_subtab_views(
    d = d,
    n_views = p$n_views,
    overlap = p$overlap,
    shuffle = p$shuffle_columns,
    column_names = column_names
  )


  view_indices <- subtab_view_indices(views = views)
  view_width <- ncol(view_indices)

  # Check binary columns
  binary_columns <- subtab_detect_binary_columns(x = x_train)

  # Create training dataset and dataloader
  train_ds <- create_tensor_dataset(x_train)

  train_dl <- torch::dataloader(train_ds,
                                batch_size = batch_size,
                                shuffle = TRUE)

  # Create validation dataset and dataloader (if required)
  val_dl <- NULL

  if (!is.null(x_val)) {
    val_ds <- create_tensor_dataset(x_val)

    val_dl <- torch::dataloader(val_ds,
                                batch_size = batch_size,
                                shuffle=FALSE)
  }

  # Create wrapper
  fitted <- subtab_wrapper |>
    luz::setup(
      loss = subtab_loss(
        num_cont = d,
        use_contrastive_loss = p$contrastive_loss,
        use_distance_loss = p$distance_loss,
        temperature = p$temperature
      ),

      optimizer = torch::optim_adam
    ) |>
    luz::set_hparams(
      num_cont = d,
      view_width = view_width,
      hidden_dims = p$hidden_dims,
      shallow = p$shallow,
      dropout = p$dropout
    ) |>
    luz::set_opt_hparams(
      lr = p$learning_rate
    ) |>
    luz::fit(
      train_dl,
      epochs = epochs,
      valid_data = val_dl,
      accelerator = device_accelerator(device),
      callbacks = list(custom_subtab_step_callback(
        view_indices = view_indices,
        noise_type = p$noise_type,
        masking_ratio = p$masking_ratio,
        noise_level = p$noise_level,
        binary_columns = binary_columns,
        noise_on_binary = p$noise_on_binary
      ))
    )


  # Save encoder and bundle
  encoder_weights <- fitted$model$main_encoder$state_dict()

  hparams <- list(
    num_cont = view_width,  # Input of the encoder: the width of ONE view
    hidden_dims = p$hidden_dims,
    shallow = p$shallow,
    dropout = p$dropout
  )

  # Create the extractor with the trained model
  extractor <- new_latter_extractor(
    method = method,
    encoder = fitted$model$main_encoder,
    encoder_hparams = hparams,
    recipe = recipe,
    metadata_for_cat = NULL,  # Subtab only numerical columns
    input_columns = setdiff(names(dataframe_train), exclude_columns),
    training = list(
      n_rows = nrow(dataframe_train),
      epochs = epochs,
      batch_size = batch_size,
      validation = validation,
      preprocess = preprocess,
      device = device
    ),
    subtab = list(
      view_indices = view_indices,  # Columns of each view
      aggregation = "mean",  # How the representation of the views are combined
      column_names = column_names  # To check that the data to transform has the same columns, in the same order
    )
  )

  return(extractor)

}



subtab_make_batch <- function(x, view_indices, shuffle_view_order = FALSE, add_noise = TRUE,
                              noise_type = "swap_noise", masking_ratio = 0.3, noise_level = 0.1,
                              binary_columns = NULL, noise_on_binary = FALSE) {

  # Permute the order of the subsets. The eligibility of the columns is computed after permuting

  # Shuffle
  if (shuffle_view_order) view_indices <- view_indices[sample.int(nrow(view_indices)), , drop = FALSE]

  # Get views
  views <- subtab_crop_views(x, view_indices)  # [n_views * B, view_width]

  if (add_noise) {

    # Select elegible based on which column is binary (if the user selected it)
    eligible <- subtab_noise_eligibility(view_indices, binary_columns, noise_on_binary, device = x$device)

    # Add noise to the elegible columns
    views <- subtab_add_noise(views, n_views = nrow(view_indices), noise_type = noise_type,
                              masking_ratio = masking_ratio, noise_level = noise_level, eligible = eligible)
  }

  list(
    input = list(x = views),
    target = list(x = x, n_views = nrow(view_indices))
  )
}



custom_subtab_step_callback <- luz::luz_callback(

  name = "subtab_custom_steps",

  initialize = function(
    view_indices,
    noise_type, # "swap_noise", "gaussian_noise", "zero_out" or "none"
    masking_ratio = 0.3,
    noise_level = 0.1,
    binary_columns = NULL,
    noise_on_binary = FALSE
  ) {

    add_noise <- noise_type != "none"

    # Checks for validation (TODO: hacer esto en todas las funciones).
    if (!is.matrix(view_indices)) stop("custom_subtab_step_callback: 'view_indices' must be the output of subtab_view_indices()")

    if (add_noise && !noise_on_binary) {
      if (is.null(binary_columns)) {
        stop("custom_subtab_step_callback: 'binary_columns' is required to protect the binary columns. ",
             "Use subtab_detect_binary_columns(x_train), or set noise_on_binary = TRUE to corrupt every column (official behaviour)")
      }
      if (length(binary_columns) < max(view_indices)) {
        stop("custom_subtab_step_callback: 'binary_columns' has fewer elements than the columns of the data")
      }
    }

    self$view_indices <- view_indices
    self$add_noise <- add_noise
    self$noise_type <- noise_type
    self$masking_ratio <- masking_ratio
    self$noise_level <- noise_level
    self$binary_columns <- binary_columns
    self$noise_on_binary <- noise_on_binary

  },


  # Train. It receives a batch from the dataloader
  on_train_batch_begin = function() {

    x <- ctx$batch$x  # Clean data

    subtab_batch <- subtab_make_batch(
      x = x,
      view_indices = self$view_indices,
      shuffle_view_order = TRUE,
      add_noise = self$add_noise,
      noise_type = self$noise_type,
      masking_ratio = self$masking_ratio,
      noise_level = self$noise_level,
      binary_columns = self$binary_columns,
      noise_on_binary = self$noise_on_binary
    )

    # Update context with permuted, shuffled and noisy samples

    ctx$input <- subtab_batch$input  # Input for forward method
    ctx$target <- subtab_batch$target  # Target variable in the loss function

  },

  # Validation
  on_valid_batch_begin = function() {
    x <- ctx$batch$x  # Clean data

    subtab_batch <- subtab_make_batch(
      x = x,
      view_indices = self$view_indices,
      shuffle_view_order = TRUE,
      add_noise = self$add_noise,
      noise_type = self$noise_type,
      masking_ratio = self$masking_ratio,
      noise_level = self$noise_level,
      binary_columns = self$binary_columns,
      noise_on_binary = self$noise_on_binary
    )

    # Update context with permuted, shuffled and noisy samples

    ctx$input <- subtab_batch$input  # Input for forward method
    ctx$target <- subtab_batch$target  # Target variable in the loss function
  }


)





############ BINNING-like PRETRAINING ############

#' Train an encoder following the 'Binning as a pretext task' objective
#'
#' @param method A \code{latter_binning} object, created with \code{binning()}.
#' @param dataframe_train A \code{data.frame} used to train the model.
#' @param exclude_columns,epochs,batch_size,validation,preprocess Training arguments. See \code{fit_extractor()}.
#' @param device \code{"cpu"} or \code{"cuda"}. See "resolve_device()"
#' @param ... Not used.
#'
#' @returns A trained "latter_extractor" with parameters needed to extract features using the \code{Binning} algorithm.
#' @exportS3Method
#' @noRd
ssl_fit.latter_binning <- function(method,
                                   dataframe_train,
                                   exclude_columns,
                                   epochs,
                                   batch_size,
                                   validation,
                                   preprocess,
                                   device = "cpu",
                                   ...) {

  # Read hyperparameters (check fit_extractor.R)
  p <- method$params

  # Load and preprocess data
  preprocessed_datasets <- prepare_data(
    dataframe_train,
    exclude_columns = exclude_columns,
    create_validation = validation > 0,
    validation_proportion = validation,
    preprocess = preprocess
  )

  x_train <- preprocessed_datasets$train_set
  x_val <- preprocessed_datasets$val_set  # May be null
  recipe <- preprocessed_datasets$recipe  # May be null
  metadata_for_cat <- preprocessed_datasets$metadata_for_cat

  #print(x_train)

  bins <- get_bins(x_train, metadata_for_cat = metadata_for_cat, T = p$n_bins, handle_categorical = p$handle_categorical)
  x_train_binned <- apply_bins(x_train, bins)

  x_val_binned <- apply_bins(x_val, bins)  # TODO: test que verifique que esto funciona si val es NULL

  # Create training dataset and dataloader
  train_ds <- create_tensor_dataset_for_binning(x_train, x_train_binned)

  train_dl <- torch::dataloader(train_ds,
                                batch_size = batch_size,
                                shuffle = TRUE)

  # Create validation dataset and dataloader (if required)
  val_dl <- NULL

  if (!is.null(x_val)) {
    val_ds <- create_tensor_dataset_for_binning(x_val, x_val_binned)

    val_dl <- torch::dataloader(val_ds,
                                batch_size = batch_size,
                                shuffle=FALSE)
  }


  num_cont <- length(metadata_for_cat$num_cols)
  cat_dims <- metadata_for_cat$cat_dims

  # Create wrapper

  fitted <- binning_wrapper |>
    luz::setup(
      loss = binning_loss(),
      optimizer = torch::optim_adam
    ) |>
    luz::set_hparams(
      num_cont = num_cont,
      cat_dims = cat_dims,
      encoder_hidden_dim = p$encoder_hidden_dim,
      encoder_num_hidden = p$encoder_layers,
      n_bins = bins$n_bins,
      T = bins$T,
      decoder_num_hidden = p$decoder_layers,
      decoder_head = "linear",
      decoder_mask_invalid = TRUE
    ) |>
    luz::set_opt_hparams(
      lr = p$learning_rate
    ) |>
    luz::fit(
      train_dl,
      epochs = epochs,
      valid_data = val_dl,
      accelerator = device_accelerator(device),
      callbacks = list(custom_binning_step_callback(
        want_corruption = p$corruption,
        corruption_rate = p$corruption_rate)
      )
    )


  # Save trained model

  hparams <- list(
    num_cont = num_cont,
    cat_dims = cat_dims,
    hidden_dim = p$encoder_hidden_dim,
    num_hidden = p$encoder_layers
  )

  extractor <- new_latter_extractor(
    method = method,
    encoder = fitted$model$binning_encoder,
    encoder_hparams = hparams,
    recipe = recipe,
    metadata_for_cat = metadata_for_cat,
    input_columns = setdiff(names(dataframe_train), exclude_columns),
    training = list(
      n_rows = nrow(dataframe_train),
      epochs = epochs,
      batch_size = batch_size,
      validation = validation,
      preprocess = preprocess,
      device = device
    )
  )

  return (extractor)

}




# Just if the user want to add corruption during the training phase
custom_binning_step_callback <- luz::luz_callback(

  name = "Binning_custom_steps",

  initialize = function(want_corruption, corruption_rate) {
    self$want_corruption <- want_corruption
    self$corruption_rate <- corruption_rate
  },

  # Train. It receives a batch from the dataloader / tensor_dataset
  on_train_batch_begin = function() {


    if (self$want_corruption){
      batch <- ctx$batch
      #target <- batch$y  # Label. Not used during pre-training

      x <- batch$x  # Data

      corrupted_batch <- corrupt_batch(x, self$corruption_rate)  # utils.R

      x_corrupted <- corrupted_batch$x_corrupted

      ctx$input <- x_corrupted  # Input for the forward method
      # We do not modify ctx$target. It comes from training dataset binned.
    }

  },


  # Validation
  on_valid_batch_begin = function() {
    #print(ctx$batch[[1]]$device)

    if (self$want_corruption){
      batch <- ctx$batch
      #target <- batch$y  # Label. Not used during pre-training

      x <- batch$x  # Data

      corrupted_batch <- corrupt_batch(x, self$corruption_rate)

      x_corrupted <- corrupted_batch$x_corrupted

      ctx$input <- x_corrupted  # Input for the forward method
      # We do not modify ctx$target. It comes from training dataset binned.
    }

  },


)






















############ VIME-like PRETRAINING ############

#' Train an encoder following the 'VIME' objective
#'
#' @param method A \code{latter_vime} object, created with \code{vime()}.
#' @param dataframe_train A \code{data.frame} used to train the model.
#' @param exclude_columns,epochs,batch_size,validation,preprocess Training arguments. See \code{fit_extractor()}.
#' @param device \code{"cpu"} or \code{"cuda"}. See "resolve_devce()"
#' @param ... Not used.
#'
#' @returns A trained "latter_extractor" with parameters needed to extract features using the \code{Vime} algorithm.
#' @exportS3Method
#' @noRd
ssl_fit.latter_vime = function(method,
                               dataframe_train,
                               exclude_columns,
                               epochs,
                               batch_size,
                               validation,
                               preprocess,
                               device = "cpu",
                               ...) {

  # Read hyperparameters (check fit_extractor.R)
  p <- method$params

  # Load and preprocess data
  preprocessed_datasets <- prepare_data(
    dataframe_train,
    exclude_columns = exclude_columns,
    create_validation = validation > 0,
    validation_proportion = validation,
    preprocess = preprocess
  )

  x_train <- preprocessed_datasets$train_set
  x_val <- preprocessed_datasets$val_set  # May be null
  recipe <- preprocessed_datasets$recipe  # May be null
  metadata_for_cat <- preprocessed_datasets$metadata_for_cat

  # Create training dataset and dataloader
  train_ds <- create_tensor_dataset(x_train)

  train_dl <- torch::dataloader(train_ds,
                                batch_size = batch_size,
                                shuffle = TRUE)

  # Create validation dataset and dataloader (if required)
  val_dl <- NULL

  if (!is.null(x_val)) {
    val_ds <- create_tensor_dataset(x_val)

    val_dl <- torch::dataloader(val_ds,
                                batch_size = batch_size,
                                shuffle=FALSE)
  }


  num_cont <- length(metadata_for_cat$num_cols)
  cat_dims <- metadata_for_cat$cat_dims


  # Create wrapper
  fitted <- vime_wrapper |>
    luz::setup(
      loss = vime_loss(alpha = p$alpha, num_cont = num_cont, cat_dims = cat_dims),
      optimizer = torch::optim_adam  # Check
    ) |>
    luz::set_hparams(
      num_cont = num_cont,
      cat_dims = cat_dims
    ) |>
    luz::set_opt_hparams(
      lr = p$learning_rate
    ) |>
    luz::fit(
      train_dl,
      epochs = epochs,
      valid_data = val_dl,
      accelerator = device_accelerator(device),
      callbacks = list(custom_vime_step_callback(corruption_rate = p$corruption_rate))
    )


  # Save trained model

  hparams <- list(
    num_cont = num_cont,
    cat_dims = cat_dims
  )

  extractor <- new_latter_extractor(
    method = method,
    encoder = fitted$model$vime_encoder,
    encoder_hparams = hparams,
    recipe = recipe,
    metadata_for_cat = metadata_for_cat,
    input_columns = setdiff(names(dataframe_train), exclude_columns),
    training = list(
      n_rows = nrow(dataframe_train),
      epochs = epochs,
      batch_size = batch_size,
      validation = validation,
      preprocess = preprocess,
      device = device
    )
  )

  return(extractor)

}





custom_vime_step_callback <- luz::luz_callback(

  name = "VIME_custom_steps",

  initialize = function(corruption_rate) {
    self$corruption_rate = corruption_rate
  },

  # Train. It receives a batch from the dataloader / tensor_dataset
  on_train_batch_begin = function() {

    #print(ctx$batch[[1]]$device)

    batch <- ctx$batch
    #target <- batch$y  # Label. Not used during pre-training

    x <- batch$x  # Data

    corrupted_batch <- corrupt_batch(x, self$corruption_rate)  # utils.R

    x_corrupted <- corrupted_batch$x_corrupted
    mask <- corrupted_batch$mask

    # Binary mask to float (0.0 , 1.0)
    mask_target <- mask$to(dtype = torch::torch_float())

    ctx$input <- x_corrupted  # Input for the forward method
    ctx$target <- list(  # Input for the "target" variable in the loss function. Not needed during forward
      mask = mask_target,
      x = x
    )




  },


  # Validation
  on_valid_batch_begin = function() {
    #print(ctx$batch[[1]]$device)

    batch <- ctx$batch
    #target <- batch$y  # Label. Not used during pre-training

    x <- batch$x  # Data

    corrupted_batch <- corrupt_batch(x, self$corruption_rate)

    x_corrupted <- corrupted_batch$x_corrupted
    mask <- corrupted_batch$mask

    # Binary mask to float (0.0 , 1.0)
    mask_target <- mask$to(dtype = torch::torch_float())


    ctx$input <- x_corrupted  # Input for the forward method
    ctx$target <- list(  # Input for the "target" variable in the loss function. Not needed during forward
      mask = mask_target,
      x = x
    )

  },


)




############ SCARF PRETRAINING ############
#' Train an encoder following the 'SCARF' objective
#'
#' @param method A \code{latter_scarf} object, created with \code{scarf()}.
#' @param dataframe_train A \code{data.frame} used to train the model.
#' @param exclude_columns,epochs,batch_size,validation,preprocess Training arguments. See \code{fit_extractor()}.
#' @param device \code{"cpu"} or \code{"cuda"}. See "resolve_device()"
#' @param ... Not used.
#'
#' @returns A trained "latter_extractor" with parameters needed to extract features using the \code{SCARF} algorithm.
#' @exportS3Method
#' @noRd
ssl_fit.latter_scarf <- function(method,
                                 dataframe_train,
                                 exclude_columns,
                                 epochs,
                                 batch_size,
                                 validation,
                                 preprocess,
                                 device = "cpu",
                                 ...) {

  # Read hyperparameters (check fit_extractor.R)
  p <- method$params

  # Load and preprocess data
  preprocessed_datasets <- prepare_data(
    dataframe_train,
    exclude_columns = exclude_columns,
    create_validation = validation > 0,
    validation_proportion = validation,
    preprocess = preprocess
  )

  x_train <- preprocessed_datasets$train_set
  x_val <- preprocessed_datasets$val_set  # May be null
  recipe <- preprocessed_datasets$recipe  # May be null
  metadata_for_cat <- preprocessed_datasets$metadata_for_cat

  # Create training dataset and dataloader
  train_ds <- create_tensor_dataset(x_train)

  train_dl <- torch::dataloader(train_ds,
                                batch_size = batch_size,
                                shuffle = TRUE)

  # Create validation dataset and dataloader (if required)
  val_dl <- NULL

  if (!is.null(x_val)) {
    val_ds <- create_tensor_dataset(x_val)

    val_dl <- torch::dataloader(val_ds,
                                batch_size = batch_size,
                                shuffle=FALSE)
  }



  fitted <- SCARF_wrapper |>
    luz::setup(
      loss = nt_xent_loss(temperature = p$temperature),
      optimizer = torch::optim_adam
    ) |>
    luz::set_hparams(
      num_cont = length(metadata_for_cat$num_cols),
      cat_dims = metadata_for_cat$cat_dims,
      hidden_dim = p$encoder_hidden_dim,
      num_hidden = p$encoder_layers,
      head_hidden_dim = p$head_hidden_dim,
      head_num_hidden = p$head_layers,
      dropout = p$dropout
    ) |>
    luz::set_opt_hparams(
      lr = p$learning_rate
    ) |>
    luz::fit(
      train_dl,
      epochs = epochs,
      valid_data = val_dl,
      accelerator = device_accelerator(device),
      callbacks = list(custom_scarf_step_callback(corruption_rate = p$corruption_rate))
    )


  # Save trained model

  hparams <- list(
    num_cont = length(metadata_for_cat$num_cols),
    cat_dims = metadata_for_cat$cat_dims,
    hidden_dim = p$encoder_hidden_dim,
    num_hidden = p$encoder_layers,
    dropout = p$dropout
  )

  extractor <- new_latter_extractor(
    method = method,
    encoder = fitted$model$main_encoder,
    encoder_hparams = hparams,
    recipe = recipe,
    metadata_for_cat = metadata_for_cat,
    input_columns = setdiff(names(dataframe_train), exclude_columns),
    training = list(
      n_rows = nrow(dataframe_train),
      epochs = epochs,
      batch_size = batch_size,
      validation = validation,
      preprocess = preprocess,
      device = device
    )
  )

  return(extractor)


}



custom_scarf_step_callback <- luz::luz_callback(

  name = "SCARF_custom_steps",

  initialize = function(corruption_rate) {
    self$corruption_rate = corruption_rate
  },



  # Train. It receives a batch from the dataloader / tensor_dataset
  on_train_batch_begin = function() {

    #print(ctx$batch[[1]]$device)

    batch <- ctx$batch
    #target <- batch$y  # Label. Not used during pre-training

    x <- batch$x  # Data

    corrupted_batch <- corrupt_batch(x, self$corruption_rate)
    x_corrupted <- corrupted_batch$x_corrupted



    ctx$input <- list(x, x_corrupted)
    #ctx$batch[[2]] <- batch$y
    #ctx$batch[[1]] <- c(x, x_corrupted)



  },


  # Validation
  on_valid_batch_begin = function() {
    batch = ctx$batch
    #target = batch$y  # Label. Not used during pre-training

    x = batch$x  # Data

    corrupted_batch <- corrupt_batch(x, self$corruption_rate)
    x_corrupted <- corrupted_batch$x_corrupted

    #ctx$target <- batch$y
    ctx$input <- list(x, x_corrupted)
  },


  # Test / predict

)



















