source("scripts/r/model_utils.R")
library(xgboost)

train <- load_partition("train")
validation <- load_partition("validation")

dtrain <- xgb.DMatrix(
  data = as.matrix(train[, FEATURES]),
  label = train$target
)

dvalidation <- xgb.DMatrix(
  data = as.matrix(validation[, FEATURES]),
  label = validation$target
)

params <- list(
  objective = "binary:logistic",
  eval_metric = "aucpr",
  eta = 0.03,
  max_depth = 4,
  min_child_weight = 20,
  subsample = 0.8,
  colsample_bytree = 0.8,
  lambda = 1,
  alpha = 0,
  tree_method = "hist",
  nthread = 4,
  seed = 133
)

set.seed(133)

cat("\nTraining XGBoost...\n")

start_time <- Sys.time()

model <- xgb.train(
  params = params,
  data = dtrain,
  nrounds = 2000,
  evals = list(
    train = dtrain,
    validation = dvalidation
  ),
  early_stopping_rounds = 50,
  maximize = TRUE,
  print_every_n = 25
)

cat("\nTraining duration:\n")
print(Sys.time() - start_time)

best_round <- as.integer(
  xgb.attributes(model)$best_iteration
) + 1L

history <- as.data.frame(attr(model, "evaluation_log"))

stopifnot(
  nrow(history) > 0,
  all(c("iter", "train_aucpr", "validation_aucpr") %in% names(history)),
  history$iter[which.max(history$validation_aucpr)] == best_round
)

probability <- predict(
  model,
  dvalidation,
  iterationrange = c(1L, best_round)
)

stopifnot(
  max(abs(probability - predict(model, dvalidation))) < 1e-7
)

cat("\nBest boosting round:", best_round, "\n")

stopifnot(
  length(probability) == nrow(validation),
  all(is.finite(probability)),
  all(probability >= 0 & probability <= 1)
)

cat("\nFeature importance:\n")
print(xgb.importance(
  model = model,
  trees = seq_len(best_round)
))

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

results$model <- "XGBoost"
results$configuration <- c("Default", "Optimized")

cat("\nValidation performance:\n")
print(results, row.names = FALSE, digits = 6)

xgb.save(
  model,
  "outputs/models/xgboost.ubj"
)

saveRDS(
  list(threshold = threshold, params = params),
  "outputs/models/xgboost_metadata.rds"
)

write_csv(
  results,
  "outputs/metrics/xgboost_validation.csv"
)

write_csv(
  as.data.frame(attr(model, "evaluation_log")),
  "outputs/metrics/xgboost_learning_curve.csv"
)

cat("\nSelected threshold:", threshold)
cat("\nXGBoost training complete.\n")
