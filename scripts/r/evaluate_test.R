source("scripts/r/model_utils.R")
library(rpart)
library(ranger)

train <- load_partition("train")
test <- load_partition("test")

logistic <- readRDS("outputs/models/logistic.rds")
tree <- readRDS("outputs/models/tree.rds")
forest <- readRDS("outputs/models/forest.rds")

selected <- read_csv(
  "outputs/metrics/selected_model.csv",
  show_col_types = FALSE
)

stopifnot(
  selected$model == "Random Forest",
  isTRUE(all.equal(selected$threshold, forest$threshold)),
  isTRUE(all.equal(logistic$threshold, 0.21)),
  isTRUE(all.equal(tree$threshold, 0.05)),
  isTRUE(all.equal(forest$threshold, 0.20)),
  max(as.Date(train$target_date)) < min(as.Date(test$date))
)

cat("\nFinal test dataset:\n")
cat("Observations:", nrow(test), "\n")
cat("Unique tickers:", length(unique(test$ticker)), "\n")
cat("First date:", as.character(min(test$date)), "\n")
cat("Last date:", as.character(max(test$date)), "\n")
cat("Positive rate:", mean(test$target), "\n")

prevalence <- mean(train$target)

baseline_probability <- rep(prevalence, nrow(test))

logistic_probability <- predict(
  logistic$model,
  newdata = test,
  type = "response"
)

tree_probability <- predict(
  tree$model,
  newdata = test,
  type = "prob"
)[, "1"]

forest_probability <- predict(
  forest$model,
  data = as.data.frame(test[, FEATURES]),
  num.threads = 4
)$predictions[, "1"]

evaluate_configuration <- function(
  name, configuration, probability, threshold
) {
  stopifnot(
    length(probability) == nrow(test),
    all(is.finite(probability)),
    all(probability >= 0 & probability <= 1)
  )

  result <- evaluate_model(
    test$target,
    probability,
    threshold
  )

  result$model <- name
  result$configuration <- configuration

  result
}

results <- rbind(
  evaluate_configuration(
    "All Negative", "Benchmark",
    baseline_probability, 0.5
  ),
  evaluate_configuration(
    "All Positive", "Benchmark",
    baseline_probability, 0
  ),
  evaluate_configuration(
    "Logistic Regression", "Default",
    logistic_probability, 0.5
  ),
  evaluate_configuration(
    "Logistic Regression", "Optimized",
    logistic_probability, logistic$threshold
  ),
  evaluate_configuration(
    "Decision Tree", "Default",
    tree_probability, 0.5
  ),
  evaluate_configuration(
    "Decision Tree", "Optimized",
    tree_probability, tree$threshold
  ),
  evaluate_configuration(
    "Random Forest", "Default",
    forest_probability, 0.5
  ),
  evaluate_configuration(
    "Random Forest", "Optimized",
    forest_probability, forest$threshold
  )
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

cat("\nFinal test performance:\n")
print(
  as.data.frame(comparison),
  row.names = FALSE,
  digits = 6
)

cat("\nConfusion matrix counts:\n")
print(
  as.data.frame(results[, c(
    "model", "configuration",
    "tp", "tn", "fp", "fn"
  )]),
  row.names = FALSE
)

stopifnot(
  all(results$tp + results$tn +
      results$fp + results$fn == nrow(test))
)

predictions <- data.frame(
  date = test$date,
  target_date = test$target_date,
  ticker = test$ticker,
  target = test$target,
  baseline_probability = baseline_probability,
  logistic_probability = logistic_probability,
  tree_probability = tree_probability,
  forest_probability = forest_probability
)

write_csv(
  results,
  "outputs/metrics/test_comparison.csv"
)

write_csv(
  predictions,
  "outputs/metrics/test_predictions.csv"
)

cat("\nFinal test evaluation complete.\n")
