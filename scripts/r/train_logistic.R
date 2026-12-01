source("scripts/r/model_utils.R")

train <- load_partition("train")
validation <- load_partition("validation")

cat("\nTraining logistic regression...\n")

model <- glm(
  MODEL_FORMULA,
  data = train,
  family = binomial(link = "logit")
)

stopifnot(model$converged)

cat("\nModel coefficients:\n")
print(summary(model)$coefficients)

probability <- predict(
  model,
  newdata = validation,
  type = "response"
)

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

results$model <- "Logistic Regression"
results$configuration <- c("Default", "Optimized")

cat("\nValidation performance:\n")
print(results, row.names = FALSE, digits = 6)

dir.create(
  "outputs/models",
  recursive = TRUE,
  showWarnings = FALSE
)

dir.create(
  "outputs/metrics",
  recursive = TRUE,
  showWarnings = FALSE
)

saveRDS(
  list(model = model, threshold = threshold),
  "outputs/models/logistic.rds"
)

write_csv(
  results,
  "outputs/metrics/logistic_validation.csv"
)

cat("\nSelected threshold:", threshold)
cat("\nLogistic regression training complete.\n")
