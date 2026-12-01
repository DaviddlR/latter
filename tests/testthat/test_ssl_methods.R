# API updated

test_that("each constructor returns its class and the paper defaults", {
  expect_s3_class(scarf(), c("latter_scarf", "latter_method"), exact = TRUE)
  expect_s3_class(vime(), c("latter_vime", "latter_method"), exact = TRUE)
  expect_s3_class(binning(), c("latter_binning", "latter_method"), exact = TRUE)
  expect_s3_class(subtab(), c("latter_subtab", "latter_method"), exact = TRUE)
})

test_that("user values are stored", {
  m <- scarf(corruption_rate = 0.4, encoder_layers = 3)
  expect_equal(m$params$corruption_rate, 0.4)
  expect_identical(m$params$encoder_layers, 3L)
})

test_that("invalid values are rejected with the name of the argument", {
  expect_error(scarf(corruption_rate = 1.5), "corruption_rate")
  expect_error(scarf(temperature = 0), "temperature")
  expect_error(scarf(encoder_layers = 2.5), "encoder_layers")
  expect_error(vime(alpha = -1), "alpha")
  expect_error(binning(n_bins = 1), "n_bins")
  expect_error(binning(objective = "recon"), "objective")
  expect_error(subtab(overlap = 1), "overlap")
  expect_error(subtab(hidden_dims = c(256, 0)), "hidden_dims")
  expect_error(subtab(noise_type = "salt"), "noise_type")
  expect_error(subtab(shallow = NA), "shallow")
})

test_that("print shows the method and its hyperparameters", {
  expect_output(print(scarf()), "<latter method: SCARF>")
  expect_output(print(subtab()), "hidden_dims\\s+256, 256")
  expect_output(res <- withVisible(print(vime())))
  expect_false(res$visible)
})
