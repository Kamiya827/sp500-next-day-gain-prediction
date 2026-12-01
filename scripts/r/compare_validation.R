source("scripts/r/model_utils.R")

train <- load_partition("train")
validation <- load_partition("validation")

prevalence <- mean(train$target)
probability <- rep(prevalence, nrow(validation))

negative <- evaluate_model(
  validation$target,
  probability,
  threshold = 0.5
)

negative$model <- "All Negative"
negative$configuration <- "Benchmark"

positive <- evaluate_model(
  validation$target,
  probability,
  threshold = 0
)

positive$model <- "All Positive"
positive$configuration <- "Benchmark"

logistic <- read_csv(
  "outputs/metrics/logistic_validation.csv",
  show_col_types = FALSE
)

tree <- read_csv(
  "outputs/metrics/tree_validation.csv",
  show_col_types = FALSE
)

forest <- read_csv(
  "outputs/metrics/forest_validation.csv",
  show_col_types = FALSE
)

results <- rbind(
  negative,
  positive,
  logistic,
  tree,
  forest
)

comparison <- results[, c(
  "model",
  "configuration",
  "threshold",
  "accuracy",
  "precision",
  "recall",
  "f1",
  "roc_auc",
  "average_precision",
  "balanced_accuracy",
  "brier_score"
)]

cat("\nComplete validation comparison:\n")
print(as.data.frame(comparison),
      row.names = FALSE, digits = 6)

candidates <- results[
  results$configuration == "Optimized",
]

candidates <- candidates[
  order(
    -candidates$average_precision,
    -candidates$roc_auc,
    -candidates$f1
  ),
]

cat("\nModel ranking:\n")
print(
  as.data.frame(candidates[, c(
    "model",
    "threshold",
    "average_precision",
    "roc_auc",
    "f1"
  )]),
  row.names = FALSE,
  digits = 6
)

cat("\nSelected model:", candidates$model[1])
cat("\nSelected threshold:", candidates$threshold[1], "\n")

write_csv(
  results,
  "outputs/metrics/validation_comparison.csv"
)

write_csv(
  candidates[1, ],
  "outputs/metrics/selected_model.csv"
)
