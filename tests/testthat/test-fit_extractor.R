# API updated


create_dummy_data <- function() {
  data.frame(
    id = 1:20,
    num1 = rnorm(20),
    num2 = runif(20),
    cat1 = factor(sample(c("a", "b"), 20, replace = TRUE)),
    target = sample(0:1, 20, replace = TRUE)
  )
}

# Simple test and output
test_that("fit_extractor with SCARF works and outputs correct structure", {
  skip_if_not_installed("torch")

  df <- create_dummy_data()
  tmp_file <- tempfile(fileext = "")

  on.exit(if (file.exists(paste0(tmp_file, ".pt"))) file.remove(paste0(tmp_file, ".pt")))

  res <- fit_extractor(
    dataframe_train = df,
    method = "scarf",
    exclude_columns = c("id", "target"),
    validation = 0.2,
    batch_size = 4,
    epochs = 1,
    save_path = tmp_file,
    preprocess = TRUE
  )

  # Check invisible return (for recipes)
  expect_type(res, "list")
  expect_named(res, c("encoder_state_dict", "encoder_hparams", "metadata_for_cat", "recipe", "bundle_type"))
  expect_equal(res$bundle_type, "scarf_bundle")

  # Save_path = something, so it saves file locally
  expect_true(file.exists(paste0(tmp_file, ".pt")))

  # Check saved file
  loaded_bundle <- torch::torch_load(paste0(tmp_file, ".pt"))
  expect_type(loaded_bundle, "list")
  expect_equal(loaded_bundle$bundle_type, "scarf_bundle")

})


# Flow with VIME
# Simple test and output
test_that("fit_extractor with VIME works and outputs correct structure", {
  skip_if_not_installed("torch")

  df <- create_dummy_data()
  tmp_file <- tempfile(fileext = "")

  on.exit(if (file.exists(paste0(tmp_file, ".pt"))) file.remove(paste0(tmp_file, ".pt")))

  res <- fit_extractor(
    dataframe_train = df,
    method = "vime",
    exclude_columns = c("id", "target"),
    validation = 0.2,
    batch_size = 4,
    epochs = 1,
    save_path = tmp_file,
    preprocess = TRUE
  )

  # Check invisible return (for recipes)
  expect_type(res, "list")
  expect_named(res, c("encoder_state_dict", "encoder_hparams", "metadata_for_cat", "recipe", "bundle_type"))
  expect_equal(res$bundle_type, "vime_bundle")

  # Save_path = something, so it saves file locally
  expect_true(file.exists(paste0(tmp_file, ".pt")))

  # Check saved file
  loaded_bundle <- torch::torch_load(paste0(tmp_file, ".pt"))
  expect_type(loaded_bundle, "list")
  expect_equal(loaded_bundle$bundle_type, "vime_bundle")

})



# Flow with Binning
# Simple test and output
test_that("fit_extractor with Binning works and outputs correct structure", {
  skip_if_not_installed("torch")

  df <- create_dummy_data()
  tmp_file <- tempfile(fileext = "")

  on.exit(if (file.exists(paste0(tmp_file, ".pt"))) file.remove(paste0(tmp_file, ".pt")))

  res <- fit_extractor(
    dataframe_train = df,
    method = "binning",
    exclude_columns = c("id", "target"),
    validation = 0.2,
    batch_size = 4,
    epochs = 1,
    save_path = tmp_file,
    preprocess = TRUE
  )

  # Check invisible return (for recipes)
  expect_type(res, "list")
  expect_named(res, c("encoder_state_dict", "encoder_hparams", "metadata_for_cat", "recipe", "bundle_type"))
  expect_equal(res$bundle_type, "binning_bundle")

  # Save_path = something, so it saves file locally
  expect_true(file.exists(paste0(tmp_file, ".pt")))

  # Check saved file
  loaded_bundle <- torch::torch_load(paste0(tmp_file, ".pt"))
  expect_type(loaded_bundle, "list")
  expect_equal(loaded_bundle$bundle_type, "binning_bundle")

})


# Flow with Subtab
# Simple test and output
test_that("fit_extractor with Subtab works and outputs correct structure", {
  skip_if_not_installed("torch")

  df <- create_dummy_data()
  tmp_file <- tempfile(fileext = "")

  on.exit(if (file.exists(paste0(tmp_file, ".pt"))) file.remove(paste0(tmp_file, ".pt")))

  subtab_args = list(n_views = 4, overlap = 0.5, shuffle_columns = FALSE, noise_type = "swap_noise")

  res <- fit_extractor(
    dataframe_train = df,
    method = subtab(overlap = 0.5),
    exclude_columns = c("id", "target"),
    validation = 0.1,
    batch_size = 256,
    epochs = 1,
    save_path = tmp_file
  )
  # Check invisible return (for recipes)
  expect_type(res, "list")
  expect_named(res, c("encoder_state_dict", "encoder_hparams", "view_indices", "n_views", "aggregation", "column_names", "recipe", "bundle_type"))
  expect_equal(res$bundle_type, "subtab_bundle")

  # Save_path = something, so it saves file locally
  expect_true(file.exists(paste0(tmp_file, ".pt")))

  # Check saved file
  loaded_bundle <- torch::torch_load(paste0(tmp_file, ".pt"))
  expect_type(loaded_bundle, "list")
  expect_equal(loaded_bundle$bundle_type, "subtab_bundle")

})



# NULL save_path
test_that("fit_extractor handles NULL save_path without writing to disk", {
  skip_if_not_installed("torch")

  df <- create_dummy_data()

  res <- fit_extractor(
    dataframe_train = df,
    method = "scarf",
    exclude_columns = c("id", "target"),
    batch_size = 4,
    epochs = 1,
    save_path = NULL
  )

  # Check only returned object
  expect_type(res, "list")
  expect_equal(res$bundle_type, "scarf_bundle")
})



# Invalid method
test_that("fit_extractor throws errors on invalid inputs", {
  skip_if_not_installed("torch")

  df <- create_dummy_data()

  # Check error
  expect_error(
    fit_extractor(df, method = "INVALID_METHOD"),
    regexp = "Unknown method"
  )

})






# The hyperparameters of the method object reach the network
test_that("fit_extractor uses the hyperparameters of the method object", {
  skip_if_not_installed("torch")

  df <- create_dummy_data()

  res <- fit_extractor(df,
                       method = scarf(encoder_hidden_dim = 16, encoder_layers = 2),
                       exclude_columns = c("id", "target"),
                       epochs = 1,
                       batch_size = 8,
                       save_path = NULL)

  expect_equal(res$encoder_hparams$hidden_dim, 16L)
  expect_equal(res$encoder_hparams$num_hidden, 2L)

  res <- fit_extractor(df,
                       method = binning(encoder_hidden_dim = 16),
                       exclude_columns = c("id", "target"),
                       epochs = 1,
                       batch_size = 8,
                       save_path = NULL)

  expect_equal(res$encoder_hparams$hidden_dim, 16L)

  res <- fit_extractor(df,
                       method = subtab(n_views = 2, hidden_dims = c(16, 16)),
                       exclude_columns = c("id", "target"),
                       epochs = 1,
                       batch_size = 8,
                       save_path = NULL)

  expect_equal(res$encoder_hparams$hidden_dims, c(16L, 16L))
  expect_equal(res$n_views, 2)

})


test_that("method names are not case sensitive", {
  skip_if_not_installed("torch")

  df <- create_dummy_data()
  res <- fit_extractor(df,
                       method = "Vime",
                       exclude_columns = c("id", "target"),
                       epochs = 1,
                       batch_size = 8,
                       save_path = NULL)

  expect_equal(res$bundle_type, "vime_bundle")

  res <- fit_extractor(df,
                       method = "VIME",
                       exclude_columns = c("id", "target"),
                       epochs = 1,
                       batch_size = 8,
                       save_path = NULL)

  expect_equal(res$bundle_type, "vime_bundle")

  res <- fit_extractor(df,
                       method = "vime",
                       exclude_columns = c("id", "target"),
                       epochs = 1,
                       batch_size = 8,
                       save_path = NULL)

  expect_equal(res$bundle_type, "vime_bundle")
})


test_that("SubTab trains without noise", {
  skip_if_not_installed("torch")

  df <- create_dummy_data()
  res <- fit_extractor(df,
                       method = subtab(noise_type = "none"),
                       exclude_columns = c("id", "target"),
                       epochs = 1,
                       batch_size = 8,
                       save_path = NULL)

  expect_equal(res$bundle_type, "subtab_bundle")
})


# Reproducibility
test_that("'seed' and set.seed() make the training reproducible", {
  skip_if_not_installed("torch")

  df <- create_dummy_data()
  weights <- function(res) as.numeric(torch::as_array(res$encoder_state_dict[[1]]))
  fit <- function(...) fit_extractor(df, method = "scarf", exclude_columns = c("id", "target"),
                                     epochs = 2, batch_size = 4, validation = 0.2, save_path = NULL, ...)

  expect_equal(weights(fit(seed = 1)), weights(fit(seed = 1)))
  expect_false(isTRUE(all.equal(weights(fit(seed = 1)), weights(fit(seed = 2)))))

  set.seed(10); a <- fit()
  set.seed(10); b <- fit()
  expect_equal(weights(a), weights(b))
})


# Checks of the common arguments
test_that("fit_extractor rejects invalid training arguments", {
  skip_if_not_installed("torch")

  df <- create_dummy_data()

  expect_error(fit_extractor(df, epochs = 0, save_path = NULL), "epochs")
  expect_error(fit_extractor(df, batch_size = 2.5, save_path = NULL), "batch_size")
  expect_error(fit_extractor(df, validation = 1, save_path = NULL), "validation")
  expect_error(fit_extractor(df, seed = "a", save_path = NULL), "seed")
  expect_error(fit_extractor(df, verbose = NA, save_path = NULL), "verbose")
})


test_that("a validation proportion that leaves no validation rows is an error", {
  skip_if_not_installed("torch")

  df <- create_dummy_data()  # 20 rows: 0.01 * 20 rounds down to 0 rows
  expect_error(
    fit_extractor(df,
                  exclude_columns = c("id", "target"),
                  epochs = 1,
                  validation = 0.01,
                  save_path = NULL),
    "no rows for validation"
  )
})





