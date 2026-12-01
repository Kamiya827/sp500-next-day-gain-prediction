source("scripts/r/model_utils.R")
library(ranger)

train <- load_partition("train")
validation <- load_partition("validation")

train$target <- factor(train$target, levels = c(0, 1))

set.seed(133)

cat("\nTraining random forest...\n")

start_time <- Sys.time()

model <- ranger(
  formula = MODEL_FORMULA,
  data = as.data.frame(train[, c(FEATURES, "target")]),
  probability = TRUE,
  num.trees = 200,
  mtry = 3,
  min.node.size = 100,
  max.depth = 12,
  sample.fraction = 0.5,
  importance = "impurity",
  num.threads = 4,
  seed = 133,
  verbose = TRUE
)

cat("\nTraining duration:\n")
print(Sys.time() - start_time)

cat("\nFeature importance:\n")
print(sort(model$variable.importance, decreasing = TRUE))

probability <- predict(
  model,
  data = as.data.frame(validation[, FEATURES]),
  num.threads = 4
)$predictions[, "1"]

stopifnot(
  all(is.finite(probability)),
  all(probability >= 0 & probability <= 1)
)

default_results <- evaluate_model(
  validation$target,
  probability,
  threshold = 0.5
)

threshold <- select_threshold(
  validation$target,
  probability
)

optimized_results <- evaluate_model(
  validation$target,
  probability,
  threshold = threshold
)

results <- rbind(
  default_results,
  optimized_results
)

results$model <- "Random Forest"
results$configuration <- c("Default", "Optimized")

cat("\nValidation performance:\n")
print(results, row.names = FALSE, digits = 6)

saveRDS(
  list(model = model, threshold = threshold),
  "outputs/models/forest.rds"
)

write_csv(
  results,
  "outputs/metrics/forest_validation.csv"
)

cat("\nSelected threshold:", threshold)
cat("\nRandom forest training complete.\n")
