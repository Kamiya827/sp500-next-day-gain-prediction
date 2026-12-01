source("scripts/r/model_utils.R")
library(xgboost)

train <- load_partition("train")
validation <- load_partition("validation")

dtrain <- xgb.DMatrix(
  as.matrix(train[, FEATURES]),
  label = train$target
)

dvalidation <- xgb.DMatrix(
  as.matrix(validation[, FEATURES]),
  label = validation$target
)

configs <- data.frame(
  configuration = c(
    "Original",
    "Shallow",
    "Moderate",
    "Deep",
    "Strong regularization",
    "Weak regularization",
    "Slow learning",
    "Fast learning",
    "Strong L2"
  ),
  max_depth = c(4, 2, 3, 6, 4, 4, 4, 4, 4),
  min_child_weight = c(20, 20, 20, 20, 100, 5, 20, 20, 20),
  eta = c(0.03, 0.03, 0.03, 0.03, 0.03, 0.03, 0.01, 0.10, 0.03),
  lambda = c(1, 1, 1, 1, 1, 1, 1, 1, 10)
)

results <- list()
best_ap <- -Inf
start_time <- Sys.time()

for (i in seq_len(nrow(configs))) {

  config <- configs[i, ]

  cat("\n")
  cat("Configuration", i, "of", nrow(configs), "\n")
  print(config)

  params <- list(
    objective = "binary:logistic",
    eval_metric = "aucpr",
    eta = config$eta,
    max_depth = config$max_depth,
    min_child_weight = config$min_child_weight,
    subsample = 0.8,
    colsample_bytree = 0.8,
    lambda = config$lambda,
    alpha = 0,
    tree_method = "hist",
    nthread = 4,
    seed = 133
  )

  set.seed(133)
  run_start <- Sys.time()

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
    print_every_n = 100
  )

  best_round <- as.integer(
    xgb.attributes(model)$best_iteration
  ) + 1L

  history <- as.data.frame(
    attr(model, "evaluation_log")
  )

  stopifnot(
    nrow(history) > 0,
    history$iter[which.max(history$validation_aucpr)] == best_round
  )

  probability <- predict(
    model,
    dvalidation,
    iterationrange = c(1L, best_round)
  )

  stopifnot(
    all(is.finite(probability)),
    all(probability >= 0 & probability <= 1),
    length(probability) == nrow(validation)
  )

  threshold <- select_threshold(
    validation$target,
    probability
  )

  metrics <- evaluate_model(
    validation$target,
    probability,
    threshold
  )

  result <- cbind(
    config,
    best_round = best_round,
    total_rounds = nrow(history),
    training_seconds = as.numeric(
      difftime(Sys.time(), run_start, units = "secs")
    ),
    metrics
  )

  results[[i]] <- result

  print(result, row.names = FALSE)

  write_csv(
    do.call(rbind, results),
    "outputs/metrics/xgboost_tuning.csv"
  )

  if (metrics$average_precision > best_ap) {

    best_ap <- metrics$average_precision

    xgb.save(
      model,
      "outputs/models/xgboost_tuned.ubj"
    )

    saveRDS(
      list(
        configuration = config,
        params = params,
        threshold = threshold,
        best_round = best_round
      ),
      "outputs/models/xgboost_tuned_metadata.rds"
    )

    write_csv(
      history,
      "outputs/metrics/xgboost_tuned_learning_curve.csv"
    )

    write_csv(
      as.data.frame(xgb.importance(
        model = model,
        trees = seq_len(best_round)
      )),
      "outputs/metrics/xgboost_tuned_importance.csv"
    )

    cat("\nNew best configuration saved.\n")
  }
}

comparison <- do.call(rbind, results)

comparison <- comparison[
  order(
    -comparison$average_precision,
    -comparison$roc_auc,
    -comparison$f1
  ),
]

write_csv(
  comparison,
  "outputs/metrics/xgboost_tuning.csv"
)

cat("\nFinal configuration ranking:\n")

print(
  comparison[, c(
    "configuration",
    "best_round",
    "threshold",
    "roc_auc",
    "average_precision",
    "f1",
    "balanced_accuracy",
    "brier_score",
    "training_seconds"
  )],
  row.names = FALSE,
  digits = 7
)

cat("\nTotal search duration:\n")
print(Sys.time() - start_time)

cat("\nHyperparameter search complete.\n")
