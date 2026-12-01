source("scripts/r/model_utils.R")
library(ggplot2)
library(dplyr)
library(ranger)

dir.create(
  "outputs/figures",
  recursive = TRUE,
  showWarnings = FALSE
)

predictions <- read_csv(
  "outputs/metrics/test_predictions.csv",
  show_col_types = FALSE
)

test_results <- read_csv(
  "outputs/metrics/test_comparison.csv",
  show_col_types = FALSE
)

validation_results <- read_csv(
  "outputs/metrics/validation_comparison.csv",
  show_col_types = FALSE
)

colors <- c(
  "Logistic Regression" = "#2563EB",
  "Decision Tree" = "#D97706",
  "Random Forest" = "#059669"
)

scores <- list(
  "Logistic Regression" = predictions$logistic_probability,
  "Decision Tree" = predictions$tree_probability,
  "Random Forest" = predictions$forest_probability
)

plot_theme <- theme_minimal(base_size = 13) +
  theme(
    plot.title = element_text(face = "bold"),
    legend.position = "bottom",
    legend.title = element_blank(),
    panel.grid.minor = element_blank()
  )

save_plot <- function(plot, filename) {
  ggsave(
    file.path("outputs/figures", filename),
    plot = plot,
    width = 9,
    height = 6,
    dpi = 300,
    bg = "white"
  )

  cat("Saved:", filename, "\n")
}

# ROC curves

roc_data <- bind_rows(
  lapply(names(scores), function(name) {
    curve <- roc(
      predictions$target,
      scores[[name]],
      levels = c(0, 1),
      direction = "<",
      quiet = TRUE
    )

    data.frame(
      fpr = 1 - curve$specificities,
      tpr = curve$sensitivities,
      model = name
    )
  })
)

roc_plot <- ggplot(
  roc_data,
  aes(fpr, tpr, color = model)
) +
  geom_abline(
    slope = 1,
    intercept = 0,
    linetype = "dashed",
    color = "gray50"
  ) +
  geom_line(linewidth = 1) +
  scale_color_manual(values = colors) +
  coord_equal() +
  labs(
    title = "ROC Curves on the Held-Out Test Set",
    subtitle = "2024–2025 | 241,896 observations",
    x = "False Positive Rate",
    y = "True Positive Rate"
  ) +
  plot_theme

save_plot(roc_plot, "test_roc_curves.png")

# Precision-recall curves

pr_data <- bind_rows(
  lapply(names(scores), function(name) {
    probability <- scores[[name]]
    idx <- order(probability, decreasing = TRUE)

    actual <- predictions$target[idx]
    probability <- probability[idx]

    endpoints <- c(
      which(diff(probability) != 0),
      length(probability)
    )

    tp <- cumsum(actual)[endpoints]

    data.frame(
      recall = tp / sum(actual),
      precision = tp / endpoints,
      model = name
    )
  })
)

pr_plot <- ggplot(
  pr_data,
  aes(recall, precision, color = model)
) +
  geom_hline(
    yintercept = mean(predictions$target),
    linetype = "dashed",
    color = "gray50"
  ) +
  geom_line(linewidth = 1) +
  scale_color_manual(values = colors) +
  coord_cartesian(
    xlim = c(0, 1),
    ylim = c(0, 1)
  ) +
  labs(
    title = "Precision-Recall Curves",
    subtitle = "Dashed line represents positive class prevalence",
    x = "Recall",
    y = "Precision"
  ) +
  plot_theme

save_plot(pr_plot, "test_precision_recall.png")

# Validation and test comparison

comparison <- bind_rows(
  validation_results %>%
    mutate(partition = "Validation"),
  test_results %>%
    mutate(partition = "Test")
) %>%
  filter(configuration == "Optimized")

comparison_plot <- ggplot(
  comparison,
  aes(model, roc_auc, fill = partition)
) +
  geom_col(
    position = position_dodge(width = 0.8),
    width = 0.7
  ) +
  geom_text(
    aes(label = sprintf("%.3f", roc_auc)),
    position = position_dodge(width = 0.8),
    vjust = -0.5,
    size = 3.8
  ) +
  geom_hline(
    yintercept = 0.5,
    linetype = "dashed",
    color = "gray50"
  ) +
  scale_y_continuous(limits = c(0, 1)) +
  scale_fill_manual(
    values = c(
      "Validation" = "#94A3B8",
      "Test" = "#2563EB"
    )
  ) +
  labs(
    title = "Model Generalization Performance",
    subtitle = "Validation versus held-out test ROC AUC",
    x = NULL,
    y = "ROC AUC"
  ) +
  plot_theme

save_plot(
  comparison_plot,
  "validation_test_comparison.png"
)

# Random forest feature importance

forest <- readRDS("outputs/models/forest.rds")
importance <- forest$model$variable.importance

importance_data <- data.frame(
  feature = names(importance),
  importance = 100 * importance / sum(importance)
)

importance_plot <- ggplot(
  importance_data,
  aes(reorder(feature, importance), importance)
) +
  geom_col(fill = "#059669", width = 0.7) +
  geom_text(
    aes(label = sprintf("%.1f%%", importance)),
    hjust = -0.15
  ) +
  coord_flip() +
  scale_y_continuous(limits = c(0, 55)) +
  labs(
    title = "Random Forest Feature Importance",
    subtitle = "Normalized impurity based importance",
    x = NULL,
    y = "Relative Importance (%)"
  ) +
  plot_theme

save_plot(
  importance_plot,
  "random_forest_importance.png"
)

cat("\nAll performance visualizations generated.\n")
