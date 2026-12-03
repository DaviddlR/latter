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


# Want_label
test_that("extract_features works with SCARF model and returns labels", {
  skip_if_not_installed("torch")

  df <- create_dummy_data()

  # Train model
  extractor <- fit_extractor(
    dataframe_train = df,
    method = "scarf",
    exclude_columns = c("id", "target"),
    epochs = 1,
    batch_size = 8
  )

  # Extract features
  features <- extract_features(
    dataframe = df,
    pretrained_model = extractor,
    exclude_columns = c("id", "target"),
    want_labels = TRUE,
    label_column = "target",
    batch_size = 8
  )

  expect_true(is.matrix(features$features))
  expect_type(features, "list")
  expect_named(features, c("features", "features_labels"))

  expect_equal(nrow(features$features), nrow(df))
  expect_equal(length(features$features_labels), nrow(df))
  expect_equal(features$features_labels, df$target)

})




# Want_label
test_that("extract_features works with VIME model and returns labels", {
  skip_if_not_installed("torch")

  df <- create_dummy_data()

  # Train model
  extractor <- fit_extractor(
    dataframe_train = df,
    method = "vime",
    exclude_columns = c("id", "target"),
    epochs = 1,
    batch_size = 8
  )

  # Extract features
  features <- extract_features(
    dataframe = df,
    pretrained_model = extractor,
    exclude_columns = c("id", "target"),
    want_labels = TRUE,
    label_column = "target",
    batch_size = 8
  )

  expect_true(is.matrix(features$features))
  expect_type(features, "list")
  expect_named(features, c("features", "features_labels"))

  expect_equal(nrow(features$features), nrow(df))
  expect_equal(length(features$features_labels), nrow(df))
  expect_equal(features$features_labels, df$target)

})


test_that("extract_features works with Binning model and returns labels", {
  skip_if_not_installed("torch")

  df <- create_dummy_data()

  # Train model
  extractor <- fit_extractor(
    dataframe_train = df,
    method = "binning",
    exclude_columns = c("id", "target"),
    epochs = 1,
    batch_size = 8
  )

  # Extract features
  features <- extract_features(
    dataframe = df,
    pretrained_model = extractor,
    exclude_columns = c("id", "target"),
    want_labels = TRUE,
    label_column = "target",
    batch_size = 8
  )

  expect_true(is.matrix(features$features))
  expect_type(features, "list")
  expect_named(features, c("features", "features_labels"))

  expect_equal(nrow(features$features), nrow(df))
  expect_equal(length(features$features_labels), nrow(df))
  expect_equal(features$features_labels, df$target)

})


test_that("extract_features works with Subtab model and returns labels", {
  skip_if_not_installed("torch")

  df <- create_dummy_data()

  subtab_args = list(n_views = 4, overlap = 0.5, shuffle_columns = FALSE, noise_type = "swap_noise")

  extractor <- fit_extractor(
    dataframe_train = df,
    method = "subtab",
    exclude_columns = c("id", "target"),
    validation = 0.1,
    batch_size = 256,
    epochs = 1
  )

  features <- extract_features(
    dataframe = df,
    pretrained_model = extractor,
    exclude_columns = c("id", "target"),
    want_labels = TRUE,
    label_column = "target",
    batch_size = 8
  )

  expect_true(is.matrix(features$features))
  expect_type(features, "list")
  expect_named(features, c("features", "features_labels"))

  expect_equal(nrow(features$features), nrow(df))
  expect_equal(length(features$features_labels), nrow(df))
  expect_equal(features$features_labels, df$target)

})



test_that("extract_features check missing label_column when want_labels = TRUE", {

  skip_if_not_installed("torch")

  df <- create_dummy_data()

  # Train model
  extractor <- fit_extractor(
    dataframe_train = df,
    method = "scarf",
    exclude_columns = c("id", "target"),
    epochs = 1,
    batch_size = 8
  )

  expect_error(
    extract_features(
      dataframe = df,
      pretrained_model = extractor,
      want_labels = TRUE,
      label_column = NULL
    ),
    regexp = "extract_features: if 'want_labels' is TRUE, then you have to specify the label column with the parameter 'label_column'"
  )
})



