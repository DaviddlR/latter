# Used to skip a test when torch or LibTorch cannot run.
skip_if_no_torch <- function() {
  testthat::skip_if_not_installed("torch")
  if (!torch::torch_is_installed()) {
    testthat::skip("LibTorch is not installed. Run torch::install_torch()")
  }
}
