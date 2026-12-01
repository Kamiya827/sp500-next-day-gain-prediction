source("scripts/r/model_utils.R")
library(rpart)

train <- load_partition("train")
validation <- load_partition("validation")

train$target <- factor(train$target, levels = c(0, 1))

cat("\nTraining decision tree...\n")

model <- rpart(
  MODEL_FORMULA,
  data = train,
  method = "class",
  control = rpart.control(
    cp = 0.0001,
    maxdepth = 8,
    minsplit = 1000,
    minbucket = 300,
    xval = 0
  )
)

cat("\nDecision tree structure:\n")
print(model)

cat("\nFeature importance:\n")
print(model$variable.importance)

probability <- predict(
  model,
  newdata = validation,
  type = "prob"
)[, "1"]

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

results$model <- "Decision Tree"
results$configuration <- c("Default", "Optimized")

cat("\nValidation performance:\n")
print(results, row.names = FALSE, digits = 6)

saveRDS(
  list(model = model, threshold = threshold),
  "outputs/models/tree.rds"
)

write_csv(
  results,
  "outputs/metrics/tree_validation.csv"
)

cat("\nSelected threshold:", threshold)
cat("\nDecision tree training complete.\n")
