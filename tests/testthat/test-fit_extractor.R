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
  skip_if_no_torch()

  df <- create_dummy_data()

  extractor <- fit_extractor(
    dataframe_train = df,
    method = "scarf",
    exclude_columns = c("id", "target"),
    validation = 0.2,
    batch_size = 4,
    epochs = 1,
    preprocess = TRUE
  )

  # Check return
  expect_type(extractor, "list")
  expect_equal(extractor$method$name, "scarf")

})


# Flow with VIME
# Simple test and output
test_that("fit_extractor with VIME works and outputs correct structure", {
  skip_if_no_torch()

  df <- create_dummy_data()

  extractor <- fit_extractor(
    dataframe_train = df,
    method = "vime",
    exclude_columns = c("id", "target"),
    validation = 0.2,
    batch_size = 4,
    epochs = 1,
    preprocess = TRUE
  )

  # Check invisible return (for recipes)
  expect_type(extractor, "list")
  expect_equal(extractor$method$name, "vime")

})



# Flow with Binning
# Simple test and output
test_that("fit_extractor with Binning works and outputs correct structure", {
  skip_if_no_torch()

  df <- create_dummy_data()

  extractor <- fit_extractor(
    dataframe_train = df,
    method = "binning",
    exclude_columns = c("id", "target"),
    validation = 0.2,
    batch_size = 4,
    epochs = 1,
    preprocess = TRUE
  )

  # Check invisible return (for recipes)
  expect_type(extractor, "list")
  expect_equal(extractor$method$name, "binning")

})


# Flow with Subtab
# Simple test and output
test_that("fit_extractor with Subtab works and outputs correct structure", {
  skip_if_no_torch()

  df <- create_dummy_data()

  subtab_args = list(n_views = 4, overlap = 0.5, shuffle_columns = FALSE, noise_type = "swap_noise")

  extractor <- fit_extractor(
    dataframe_train = df,
    method = subtab(overlap = 0.5),
    exclude_columns = c("id", "target"),
    validation = 0.1,
    batch_size = 256,
    epochs = 1
  )
  # Check invisible return (for recipes)
  expect_type(extractor, "list")
  expect_equal(extractor$method$name, "subtab")


})





# Invalid method
test_that("fit_extractor throws errors on invalid inputs", {
  skip_if_no_torch()

  df <- create_dummy_data()

  # Check error
  expect_error(
    fit_extractor(df, method = "INVALID_METHOD"),
    regexp = "Unknown method"
  )

})






# The hyperparameters of the method object reach the network
test_that("fit_extractor uses the hyperparameters of the method object", {
  skip_if_no_torch()

  df <- create_dummy_data()

  extractor <- fit_extractor(
    df,
    method = scarf(encoder_hidden_dim = 16, encoder_layers = 2),
    exclude_columns = c("id", "target"),
    epochs = 1,
    batch_size = 8
  )

  expect_equal(extractor$method$params$encoder_hidden_dim, 16L)
  expect_equal(extractor$method$params$encoder_layers, 2L)

  extractor <- fit_extractor(
    df,
    method = binning(encoder_hidden_dim = 16),
    exclude_columns = c("id", "target"),
    epochs = 1,
    batch_size = 8
  )

  expect_equal(extractor$method$params$encoder_hidden_dim, 16L)

  extractor <- fit_extractor(
    df,
    method = subtab(n_views = 2, hidden_dims = c(16, 16)),
    exclude_columns = c("id", "target"),
    epochs = 1,
    batch_size = 8
  )

  expect_equal(extractor$method$params$hidden_dims, c(16L, 16L))
  expect_equal(extractor$method$params$n_views, 2)

})


test_that("method names are not case sensitive", {
  skip_if_no_torch()

  df <- create_dummy_data()
  extractor <- fit_extractor(df,
                       method = "Vime",
                       exclude_columns = c("id", "target"),
                       epochs = 1,
                       batch_size = 8)

  expect_equal(extractor$method$name, "vime")

  extractor <- fit_extractor(df,
                       method = "VIME",
                       exclude_columns = c("id", "target"),
                       epochs = 1,
                       batch_size = 8)

  expect_equal(extractor$method$name, "vime")

  extractor <- fit_extractor(df,
                       method = "vime",
                       exclude_columns = c("id", "target"),
                       epochs = 1,
                       batch_size = 8)

  expect_equal(extractor$method$name, "vime")
})


test_that("SubTab trains without noise", {
  skip_if_no_torch()

  df <- create_dummy_data()
  extractor <- fit_extractor(df,
                       method = subtab(noise_type = "none"),
                       exclude_columns = c("id", "target"),
                       epochs = 1,
                       batch_size = 8)

  expect_equal(extractor$method$name, "subtab")
})


# Reproducibility
test_that("'seed' and set.seed() make the training reproducible", {
  skip_if_no_torch()

  df <- create_dummy_data()
  weights <- function(res) as.numeric(torch::as_array(torch::torch_load(res$weights)[[1]]))
  fit <- function(...) fit_extractor(df, method = "scarf", exclude_columns = c("id", "target"),
                                     epochs = 2, batch_size = 4, validation = 0.2, ...)

  expect_equal(weights(fit(seed = 1)), weights(fit(seed = 1)))
  expect_false(isTRUE(all.equal(weights(fit(seed = 1)), weights(fit(seed = 2)))))

  set.seed(10); a <- fit()
  set.seed(10); b <- fit()
  expect_equal(weights(a), weights(b))
})


# Checks of the common arguments
test_that("fit_extractor rejects invalid training arguments", {
  skip_if_no_torch()

  df <- create_dummy_data()

  expect_error(fit_extractor(df, epochs = 0), "epochs")
  expect_error(fit_extractor(df, batch_size = 2.5), "batch_size")
  expect_error(fit_extractor(df, validation = 1), "validation")
  expect_error(fit_extractor(df, seed = "a"), "seed")
  expect_error(fit_extractor(df, verbose = NA), "verbose")
})


test_that("a validation proportion that leaves no validation rows is an error", {
  skip_if_no_torch()

  df <- create_dummy_data()  # 20 rows: 0.01 * 20 rounds down to 0 rows
  expect_error(
    fit_extractor(df,
                  exclude_columns = c("id", "target"),
                  epochs = 1,
                  validation = 0.01),
    "no rows for validation"
  )
})


# The training data is checked before training
test_that("fit_extractor rejects invalid training data", {
  df <- create_dummy_data()

  expect_error(fit_extractor(as.matrix(df[, c("num1", "num2")])), "must be a data.frame")
  expect_error(fit_extractor(df, exclude_columns = c("id", "tarjet")), "not in the data: tarjet")
  expect_error(fit_extractor(df, exclude_columns = 1), "character vector")
  expect_error(fit_extractor(df, exclude_columns = names(df)), "no columns left")
  expect_error(fit_extractor(df[1, ], exclude_columns = c("id", "target")), "at least 2 rows")
})

test_that("missing or infinite values in the training data are an error", {
  df <- create_dummy_data()

  df_na <- df
  df_na$num1[3] <- NA
  df_na$cat1[5] <- NA
  expect_error(fit_extractor(df_na, exclude_columns = c("id", "target")), "missing or infinite values .*: num1, cat1")

  df_inf <- df
  df_inf$num2[1] <- Inf
  expect_error(fit_extractor(df_inf, method = "vime", exclude_columns = c("id", "target")), "num2")

  # Excluded columns can have missing values
  skip_if_no_torch()
  df_na_excluded <- df
  df_na_excluded$target[1] <- NA
  expect_s3_class(
    fit_extractor(df_na_excluded, exclude_columns = c("id", "target"), epochs = 1, device = "cpu"),
    "latter_extractor"
  )
})

test_that("SubTab needs at least as many columns as views", {
  skip_if_no_torch()

  df <- create_dummy_data()
  expect_error(
    fit_extractor(df[, c("num1", "num2")], method = subtab(n_views = 4), epochs = 1, device = "cpu"),
    "n_views = 4 needs at least 4 columns, but the data has 2"
  )
})


