library(readr)
library(pROC)

FEATURES <- c(
  "return_1d",
  "return_5d",
  "return_10d",
  "return_20d",
  "relative_volume_20",
  "volatility_20"
)

MODEL_FORMULA <- reformulate(FEATURES, response = "target")

load_partition <- function(partition) {
  path <- file.path("data/interim", paste0(partition, ".csv"))

  df <- read_csv(path, show_col_types = FALSE)

  stopifnot(
    all(c(FEATURES, "target") %in% names(df)),
    all(complete.cases(df[, c(FEATURES, "target")])),
    all(df$target %in% c(0, 1)),
    all(is.finite(as.matrix(df[, FEATURES])))
  )

  df
}

average_precision <- function(actual, probability) {
  order_idx <- order(probability, decreasing = TRUE)

  actual <- actual[order_idx]
  probability <- probability[order_idx]

  endpoints <- c(
    which(diff(probability) != 0),
    length(probability)
  )

  tp <- cumsum(actual)[endpoints]
  precision <- tp / endpoints
  recall <- tp / sum(actual)

  sum(diff(c(0, recall)) * precision)
}

evaluate_model <- function(actual, probability, threshold = 0.5) {
  predicted <- as.integer(probability >= threshold)

  tp <- sum(actual == 1 & predicted == 1)
  tn <- sum(actual == 0 & predicted == 0)
  fp <- sum(actual == 0 & predicted == 1)
  fn <- sum(actual == 1 & predicted == 0)

  precision <- if (tp + fp == 0) 0 else tp / (tp + fp)
  recall <- tp / (tp + fn)
  specificity <- tn / (tn + fp)

  f1 <- if (precision + recall == 0) {
    0
  } else {
    2 * precision * recall / (precision + recall)
  }

  roc_auc <- as.numeric(
    auc(roc(
      actual,
      probability,
      levels = c(0, 1),
      direction = "<",
      quiet = TRUE
    ))
  )

  data.frame(
    threshold = threshold,
    accuracy = mean(actual == predicted),
    precision = precision,
    recall = recall,
    specificity = specificity,
    balanced_accuracy = (recall + specificity) / 2,
    f1 = f1,
    roc_auc = roc_auc,
    average_precision = average_precision(actual, probability),
    brier_score = mean((probability - actual)^2),
    tp = tp,
    tn = tn,
    fp = fp,
    fn = fn
  )
}

select_threshold <- function(actual, probability) {
  thresholds <- seq(0.05, 0.95, by = 0.01)

  scores <- sapply(thresholds, function(threshold) {
    predicted <- probability >= threshold

    tp <- sum(actual == 1 & predicted)
    fp <- sum(actual == 0 & predicted)
    fn <- sum(actual == 1 & !predicted)

    denominator <- 2 * tp + fp + fn

    if (denominator == 0) 0 else 2 * tp / denominator
  })

  thresholds[which.max(scores)]
}
