# Prints the dip and p value of R's diptest for each sample of R_DIPTEST in tests/test_curated_series_modality_minima.py, built as the test builds it.
library(diptest)
golden <- 0.6180339887498949
samples <- list(
  four = c(0, 0.1, 0.9, 1),
  seven = c(0, 0.05, 0.1, 0.5, 0.9, 0.95, 1),
  golden_12 = ((0:11 + 1) * golden) %% 1,
  sine_40 = sin(0:39 * 1.7),
  ties_50 = round(sin(0:49 * 0.9) * 4),
  two_modes_60 = c(sqrt(0:29), 7 + sqrt(0:29)),
  three_modes_99 = c(cos(0:32), 4 + cos(0:32), 8 + cos(0:32)),
  skewed_101 = exp(2 * sin(0:100 * 2.3)),
  heavy_tails_500 = tan((((0:499 + 1) * golden) %% 1 - 0.5) * 3)
)
set.seed(20261213)
for (name in names(samples)) {
  x <- round(samples[[name]], 12)
  cat(name, format(dip(x), digits = 17), format(dip.test(x, simulate.p.value = TRUE, B = 100000)$p.value, digits = 6), "\n")
}
