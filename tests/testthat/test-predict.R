create_dummy_data <- function(n = 20) {
  data.frame(
    id = seq_len(n),
    num1 = rnorm(n),
    num2 = runif(n),
    cat1 = factor(sample(c("a", "b"), n, replace = TRUE)),
    target = sample(0:1, n, replace = TRUE)
  )
}

fit_small <- function(df, method = "scarf", ...) {
  fit_extractor(df, method = method, exclude_columns = c("id", "target"),
                epochs = 1, batch_size = 8, seed = 1, ...)
}




test_that("predict() returns a tibble with one row per row and one column per latent dimension", {
  skip_if_no_torch()

  df <- create_dummy_data()

  for (method in list(scarf(encoder_hidden_dim = 8, head_hidden_dim = 8),
                      vime(),
                      binning(encoder_hidden_dim = 8),
                      subtab(n_views = 2, hidden_dims = c(8, 8)))) {
    extractor <- fit_small(df, method = method)
    latent <- predict(extractor, df, batch_size = 8)

    expect_s3_class(latent, "tbl_df")
    expect_equal(nrow(latent), nrow(df), label = method$label)
    expect_equal(names(latent), paste0("extracted_dim_", seq_len(extractor$latent_dim)), label = method$label)
    expect_true(all(vapply(latent, is.numeric, logical(1))))
  }
})


test_that("predict() ignores extra columns and the order of the columns", {
  skip_if_no_torch()

  df <- create_dummy_data()
  extractor <- fit_small(df)
  expected <- predict(extractor, df)

  # Without the excluded columns
  expect_equal(predict(extractor, df[, c("num1", "num2", "cat1")]), expected)

  # Columns in another order and a new column
  df2 <- df[, rev(names(df))]
  df2$other <- "x"
  expect_equal(predict(extractor, df2), expected)

  # A tibble
  expect_equal(predict(extractor, tibble::as_tibble(df)), expected)
})


test_that("predict() keeps the order of the rows and does not depend on batch_size", {
  skip_if_no_torch()

  df <- create_dummy_data()
  extractor <- fit_small(df)

  expected <- predict(extractor, df, batch_size = 256, device = "cpu")
  expect_equal(predict(extractor, df, batch_size = 3, device = "cpu"), expected, tolerance = 1e-4)

  # One row at a time gives the same rows
  expect_equal(predict(extractor, df[5, ], device = "cpu"), expected[5, ], tolerance = 1e-4)
})


test_that("predict() gives an error if a training column is missing", {
  skip_if_no_torch()

  df <- create_dummy_data()
  extractor <- fit_small(df)

  expect_error(predict(extractor, df[, c("num1", "cat1")]), "does not have these columns.*num2")
  expect_error(predict(extractor, as.matrix(df)), "must be a data.frame")
})


test_that("predict() with zero rows returns an empty tibble", {
  skip_if_no_torch()

  df <- create_dummy_data()
  extractor <- fit_small(df, method = scarf(encoder_hidden_dim = 8))
  latent <- predict(extractor, df[0, ])

  expect_equal(dim(latent), c(0L, 8L))
})

test_that("predict() gives an error with missing values in the columns of the extractor", {
  skip_if_no_torch()

  df <- create_dummy_data()
  extractor <- fit_small(df)

  df_na <- df
  df_na$num2[2] <- NA
  expect_error(predict(extractor, df_na), "The data has missing or infinite values .*: num2")

  # Other columns can have missing values
  df_na <- df
  df_na$target[1] <- NA
  expect_equal(nrow(predict(extractor, df_na)), nrow(df))
})



test_that("predict() with zero rows returns an empty tibble", {
  skip_if_no_torch()

  df <- create_dummy_data()
  extractor <- fit_small(df, method = scarf(encoder_hidden_dim = 8))
  latent <- predict(extractor, df[0, ])

  expect_equal(dim(latent), c(0L, 8L))
})



test_that("predict() uses the preprocessing of the training (preprocess = FALSE too)", {
  skip_if_no_torch()

  df <- create_dummy_data()

  # preprocess = FALSE: no recipe
  extractor <- fit_small(df, preprocess = FALSE)
  expect_null(extractor$recipe)
  expect_equal(nrow(predict(extractor, df)), nrow(df))

  # preprocess = TRUE: new categories go to the "unknown" level and do not fail
  extractor <- fit_small(df, preprocess = TRUE)
  df_new <- df
  df_new$cat1 <- factor(rep("z", nrow(df)))
  expect_equal(nrow(predict(extractor, df_new)), nrow(df))
})


# device

test_that("resolve_device() chooses the device", {
  local_mocked_bindings(cuda_available = function() FALSE)
  expect_equal(resolve_device("auto"), "cpu")
  expect_equal(resolve_device("cpu"), "cpu")
  expect_error(resolve_device("cuda"), "no CUDA GPU")
  expect_error(resolve_device("gpu"), "'device' must be one of")

  local_mocked_bindings(cuda_available = function() TRUE)
  expect_equal(resolve_device("auto"), "cuda")
  expect_equal(resolve_device("cuda"), "cuda")
})


test_that("fit_extractor() and predict() work on the CPU", {
  skip_if_no_torch()

  df <- create_dummy_data()
  extractor <- fit_small(df, device = "cpu")

  expect_equal(extractor$training$device, "cpu")
  expect_equal(nrow(predict(extractor, df, device = "cpu")), nrow(df))
})


test_that("CPU and GPU give the same representation", {
  skip_if_no_torch()
  skip_if_not(torch::cuda_is_available(), "No CUDA GPU")

  df <- create_dummy_data()

  for (method in c("scarf", "vime", "binning", "subtab")) {
    extractor <- fit_small(df, method = method, device = "cuda")
    expect_equal(extractor$training$device, "cuda")

    expect_equal(predict(extractor, df, device = "cpu"), predict(extractor, df, device = "cuda"),
                 tolerance = 1e-4, label = method)
  }
})


test_that("'device' = \"cuda\" without a GPU is an error before training", {
  skip_if_no_torch()
  local_mocked_bindings(cuda_available = function() FALSE)  # Simulate that there is no GPU (every call to cuda_available() returns FALSE)

  df <- create_dummy_data()
  expect_error(fit_small(df, device = "cuda"), "no CUDA GPU")

  extractor <- fit_small(df, device = "cpu")
  expect_error(predict(extractor, df, device = "cuda"), "no CUDA GPU")
})


test_that("step_extract_latent() accepts and check 'device'", {
  skip_if_no_torch()

  df <- create_dummy_data()
  df$target <- factor(df$target)

  rec <- recipes::recipe(target ~ num1 + num2 + cat1, data = df) |>
    step_extract_latent(recipes::all_predictors(), method = scarf(encoder_hidden_dim = 8),
                        epochs = 1, batch_size = 8, seed = 1, device = "cpu")

  prepped <- recipes::prep(rec, training = df)
  expect_equal(prepped$steps[[1]]$pretrained_model$training$device, "cpu")
  expect_equal(dim(recipes::bake(prepped, new_data = df)), c(nrow(df), 9L))

  expect_error(step_extract_latent(rec, recipes::all_predictors(), device = "gpu"), "'device' must be one of")
})


test_that("predict uses the 'prefix' term", {
  skip_if_no_torch()

  df <- create_dummy_data()
  extractor <- fit_small(df, method = scarf(encoder_hidden_dim = 8, head_hidden_dim = 8))

  latent <- predict(extractor, df, prefix = "scarf_")
  expect_equal(names(latent), paste0("scarf_", 1:8))
  expect_equal(unname(as.matrix(latent)), unname(as.matrix(predict(extractor, df))))

  expect_error(predict(extractor, df, prefix = ""), "'prefix' must be a single non-empty string")
  expect_error(predict(extractor, df, prefix = c("a", "b")), "'prefix' must be a single non-empty string")
  expect_error(predict(extractor, df, prefix = NA_character_), "'prefix' must be a single non-empty string")
})
