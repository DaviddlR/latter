create_dummy_data <- function(n = 30) {
  data.frame(
    id = seq_len(n),
    num1 = rnorm(n),
    num2 = runif(n),
    cat1 = factor(sample(c("a", "b"), n, replace = TRUE)),  # 4 columns after one-hot: SubTab splits them evenly
    target = sample(0:1, n, replace = TRUE)
  )
}

fit_small <- function(df, method = "scarf", ...) {
  fit_extractor(df, method = method, exclude_columns = c("id", "target"),
                epochs = 1, batch_size = 8, seed = 1, ...)
}

features_of <- function(extractor, df) {
  as.matrix(predict(extractor, df, batch_size = 8))
}





test_that("the latent dimension is right for every method", {
  skip_if_not_installed("torch")

  df <- create_dummy_data()

  for (method in list(scarf(encoder_hidden_dim = 8, head_hidden_dim = 8),
                      vime(),
                      binning(encoder_hidden_dim = 8),
                      subtab(n_views = 2, hidden_dims = c(8, 8)))) {
    extractor <- fit_small(df, method = method)
    expect_equal(ncol(features_of(extractor, df)), extractor$latent_dim, label = method$label)
  }
})

test_that("save_extractor() and load_extractor() keep the extractor", {
  skip_if_not_installed("torch")

  df <- create_dummy_data()
  extractor <- fit_small(df)

  path <- withr::local_tempfile(fileext = ".rds")
  expect_invisible(save_extractor(extractor, path))
  expect_true(file.exists(path))

  loaded <- load_extractor(path)
  expect_s3_class(loaded, "latter_extractor")
  expect_equal(features_of(loaded, df), features_of(extractor, df))
})

test_that("saveRDS() and readRDS() work with the four methods", {
  skip_if_not_installed("torch")

  df <- create_dummy_data()

  for (method in list(scarf(encoder_hidden_dim = 8, head_hidden_dim = 8),
                      vime(),
                      binning(encoder_hidden_dim = 8),
                      subtab(n_views = 2, hidden_dims = c(8, 8)))) {
    extractor <- fit_small(df, method = method)

    path <- withr::local_tempfile(fileext = ".rds")
    saveRDS(extractor, path)

    expect_equal(features_of(readRDS(path), df), features_of(extractor, df), label = method$label)
  }
})



test_that("save_extractor() and load_extractor() check their input", {
  skip_if_not_installed("torch")

  expect_error(save_extractor(list(a = 1), tempfile()), "output of fit_extractor")
  expect_error(load_extractor("this/file/does/not/exist.rds"), "does not exist")
  expect_error(load_extractor(c("a", "b")), "single file path")

  # A file that is not an extractor
  path <- withr::local_tempfile(fileext = ".rds")
  saveRDS(data.frame(x = 1), path)
  expect_error(load_extractor(path), "does not contain a latter extractor")

  # A file that is not an RDS
  path_pt <- withr::local_tempfile(fileext = ".pt")
  writeLines("not an rds", path_pt)
  expect_error(load_extractor(path_pt), "could not be read")
})


test_that("as_extractor() accepts an extractor or a path, and rejects anything else", {
  skip_if_not_installed("torch")

  extractor <- fit_small(create_dummy_data())
  path <- withr::local_tempfile(fileext = ".rds")
  save_extractor(extractor, path)

  expect_identical(as_extractor(extractor), extractor)
  expect_s3_class(as_extractor(path), "latter_extractor")
  expect_error(as_extractor(list(a = 1)), "output of fit_extractor")
})



test_that("a prepped recipe with step_extract_latent can be saved with saveRDS()", {
  skip_if_not_installed("torch")
  skip_if_not_installed("recipes")

  df <- create_dummy_data()
  df$target <- factor(df$target)

  rec <- recipes::recipe(target ~ num1 + num2 + cat1, data = df) |>
    recipes::step_normalize(recipes::all_numeric_predictors()) |>
    step_extract_latent(recipes::all_predictors(), method = scarf(encoder_hidden_dim = 8),
                        epochs = 1, batch_size = 8, seed = 1)

  prepped <- recipes::prep(rec, training = df)
  expected <- recipes::bake(prepped, new_data = df)

  path <- withr::local_tempfile(fileext = ".rds")
  saveRDS(prepped, path)

  expect_equal(recipes::bake(readRDS(path), new_data = df), expected)
})


test_that("print() shows the method, the columns and the latent dimension", {
  skip_if_not_installed("torch")

  extractor <- fit_small(create_dummy_data(), method = scarf(encoder_hidden_dim = 16))

  expect_output(print(extractor), "<latter_extractor> SCARF")
  expect_output(print(extractor), "Input columns: +3 \\(num1, num2, cat1\\)")
  expect_output(print(extractor), "Latent dimension: +16")
  expect_output(print(extractor), "30 rows, 1 epochs, batch size 8")
  expect_output(print(extractor), "Preprocessing: +recipe")

})

