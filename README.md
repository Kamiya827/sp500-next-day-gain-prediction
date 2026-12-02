# Predicting Next-Day S&P 500 Stock Gains Using Historical Market Data

CSDS 133 Introduction to Data Science project by Logan Leong and Ariel.

## Research Question

Can historical stock market data help predict whether an S&P 500 constituent will experience a closing price gain of at least 1% during the next trading session?

## Project Overview

This project investigates the predictive information contained in historical stock returns, trading volume, volatility, momentum, and broader market conditions using statistical and machine learning methods.

The prediction target is binary:

- `1`: The stock's closing price increases by at least 1% during the next trading session.
- `0`: The stock's closing price increases by less than 1%, remains unchanged, or decreases.

Predictions use information available at the market close on the prediction date.

The project consists of two research phases:

- **Phase 1:** Historical data preparation, baseline feature engineering, statistical modeling, model selection, and independent test evaluation.
- **Phase 2:** Expanded feature engineering, GPU accelerated hyperparameter optimization, feature ablation, ensemble experimentation, probability calibration, and selective prediction analysis.

## Dataset

The original modeling dataset contains 1,100,462 observations across 571 ticker symbols from January 2016 through December 2025.

Historical S&P 500 membership is used to reduce survivorship bias by accounting for changes in index composition over time.

The data preparation pipeline includes:

- Historical price and volume acquisition using Yahoo Finance.
- Historical index membership reconstruction.
- Ticker mapping and historical ticker recovery.
- Price quality validation and filtering.
- Trading calendar alignment.
- Prediction target construction.
- Historical feature engineering.
- Chronological dataset partitioning.

### Experimental Design

| Partition | Period | Purpose |
|---|---|---|
| Training | 2016 through 2022 | Model fitting and hyperparameter optimization |
| Validation | 2023 | Model selection and exploratory analysis |
| Testing | 2024 through 2025 | Original independent model evaluation |

Observations whose prediction targets cross partition boundaries are excluded.

Hyperparameter optimization uses three expanding chronological folds with evaluation years of 2020, 2021, and 2022.

Phase 2 experiments are restricted to development data. The original independent test results remain unchanged.

## Phase 1: Original Predictive Modeling

### Original Features

| Feature | Description |
|---|---|
| `return_1d` | Previous one trading day price return |
| `return_5d` | Previous five trading day price return |
| `return_10d` | Previous ten trading day price return |
| `return_20d` | Previous twenty trading day price return |
| `relative_volume_20` | Current volume divided by the average volume of the previous twenty trading sessions |
| `volatility_20` | Standard deviation of the most recent twenty daily returns |

Feature calculations are performed separately for each stock. Trading session continuity is checked to prevent calculations from using incomplete historical windows.

### Models

The original modeling pipeline evaluates:

- All negative and all positive benchmarks.
- Logistic regression.
- Decision tree.
- Random forest.

XGBoost was subsequently introduced during extended model development.

Average precision is emphasized because positive events represent approximately 24% of observations, making classification accuracy alone an insufficient measure of predictive performance.

### Independent Test Results

The independent test dataset contains 241,896 observations, including 58,420 positive events.

| Model | Validation Average Precision | Test Average Precision | Test ROC AUC |
|---|---:|---:|---:|
| Random ranking reference | 0.239695 | 0.241509 | 0.500000 |
| Logistic regression | 0.297186 | 0.302576 | 0.586230 |
| Decision tree | 0.269815 | 0.274086 | 0.563147 |
| Random forest | 0.298900 | 0.302879 | 0.587852 |

Random forest was selected using validation performance.

At its selected classification threshold of 0.20, the random forest achieved the following independent test results:

| Metric | Value |
|---|---:|
| Accuracy | 41.22% |
| Precision | 26.59% |
| Recall | 81.43% |
| Specificity | 28.42% |
| Balanced accuracy | 54.92% |
| F1 score | 0.400895 |
| ROC AUC | 0.587852 |
| Average precision | 0.302879 |

The selected model achieved approximately 25.4% higher average precision than the random ranking reference.

These results indicate modest predictive information in historical market data while demonstrating the limitations of individual classification decisions.

## Phase 2: Expanded Predictive Modeling

### Expanded Features

Phase 2 expands the original six predictors to 30 features representing:

- Historical returns and momentum.
- Historical volatility.
- Trading volume.
- Intraday price behavior.
- Market conditions.
- Cross sectional rankings.

The expanded development dataset contains 858,070 observations before partition boundary exclusions.

| Partition | Observations |
|---|---:|
| Training | 739,960 |
| Validation | 117,641 |

### GPU Accelerated Optimization

XGBoost and Optuna are used for GPU accelerated hyperparameter optimization.

| Experiment | Trials | Chronological Folds |
|---|---:|---:|
| Original six feature optimization | 300 | 3 |
| Expanded feature optimization | 500 | 3 |
| Total | 800 | |

The expanded optimization evaluated 1,500 model fits in approximately 25 minutes and 32 seconds.

The best expanded configuration achieved a mean walk forward average precision of 0.369528 across its optimization folds.

### Exploratory Validation Results

| Model | Validation Average Precision |
|---|---:|
| Random ranking reference | 0.239695 |
| Logistic regression | 0.297186 |
| Random forest | 0.298900 |
| Original XGBoost | 0.299104 |
| GPU optimized six feature XGBoost | 0.298588 |
| Expanded untuned XGBoost | 0.308611 |
| Expanded optimized XGBoost | 0.309162 |
| Selected 25 feature XGBoost | 0.310562 |
| Best ensemble | 0.310645 |

Expanding the predictor set contributed more to validation performance than additional hyperparameter optimization.

The selected 25 feature XGBoost model achieved nearly identical average precision to the best ensemble while maintaining a simpler model structure.

These results are exploratory validation findings and should not be interpreted as independent test performance.

### Feature Ablation

Feature ablation evaluates the contribution of different predictor groups by removing selected groups from the expanded model.

Removing volatility features reduced average precision by 6.67% relative to the full expanded model.

A model containing only eight volatility features achieved an average precision of 0.309408.

These findings suggest that historical price variability provides the strongest predictive information among the feature groups examined.

Feature importance measures represent normalized average split gain rather than causal relationships.

### Probability Calibration

Platt scaling and isotonic regression are evaluated using chronological partitions within the 2023 validation period.

| Partition | Period | Observations |
|---|---|---:|
| Calibration | January through June 2023 | 57,889 |
| Evaluation | July through December 2023 | 59,279 |

Platt scaling was selected based on its Brier score, logarithmic loss, preservation of ranking performance, and avoidance of extreme probability estimates.

Expected calibration error decreased from 0.012699 to 0.004975, representing a reduction of approximately 60.8%.

### Selective Prediction

Calibrated probabilities are used to investigate whether higher ranked predictions contain a greater concentration of positive events.

During the second half of 2023:

| Selection | Observed Positive Event Frequency |
|---|---:|
| All observations | 22.12% |
| Approximately the highest ranked 1% of stocks each day | 36.16% |

The daily selection procedure achieved approximately 1.63 times the overall positive event frequency.

Calibrated probabilities represent estimated event probabilities rather than guarantees or statistical confidence intervals.

## Key Findings

1. Historical market data contains modest predictive information for identifying stocks that gain at least 1% during the following trading session.
2. The original random forest retained similar ranking performance during the independent test period.
3. Expanded feature engineering contributed more to validation performance than additional hyperparameter optimization.
4. Historical volatility provided the strongest predictive information among the feature groups examined.
5. Probability calibration improved the agreement between estimated probabilities and observed event frequencies.
6. Selective prediction concentrated positive events among higher ranked stocks during the exploratory evaluation period.

## Repository Structure

```text
.
├── data/
│   ├── raw/
│   ├── membership/
│   ├── processed/
│   └── interim/
├── docs/
│   ├── phase2_methodology.md
│   └── price_conventions.md
├── scripts/
│   ├── python/
│   └── r/
├── outputs/
│   ├── figures/
│   │   └── phase2/
│   ├── gpu/
│   │   └── expanded/
│   ├── metrics/
│   └── models/
├── presentation/
├── requirements.txt
├── requirements-gpu.txt
└── README.md
```

| Directory | Purpose |
|---|---|
| `data/raw` | Downloaded historical market data |
| `data/membership` | Historical index membership, ticker mappings, and price quality rules |
| `data/processed` | Cleaned historical price data |
| `data/interim` | Modeling datasets and chronological partitions |
| `scripts/python` | Data engineering, GPU modeling, calibration, and research analysis |
| `scripts/r` | Original statistical modeling and independent evaluation |
| `outputs/metrics` | Original model evaluation metrics and predictions |
| `outputs/models` | Original trained models and model metadata |
| `outputs/gpu` | GPU optimization results and generated artifacts |
| `outputs/figures` | Research visualizations |
| `docs` | Detailed methodological documentation |
| `presentation` | Quarto presentation materials |

Large datasets, trained models, prediction files, and optimization databases are stored separately from Git where appropriate.

## Technical Implementation

### Python

Python is used for historical data acquisition, data validation, feature engineering, GPU accelerated modeling, hyperparameter optimization, probability calibration, and visualization.

Create a virtual environment:

```bash
python -m venv .venv
```

Activate the environment on macOS or Linux:

```bash
source .venv/bin/activate
```

Activate the environment on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install the core dependencies:

```bash
python -m pip install -r requirements.txt
```

For GPU accelerated experiments, install the additional dependencies:

```bash
python -m pip install -r requirements-gpu.txt
```

### R

R is used for the original statistical modeling, model comparison, independent test evaluation, and research visualization.

Core R packages include:

```r
install.packages(c(
  "readr",
  "dplyr",
  "ggplot2",
  "pROC",
  "rpart",
  "ranger",
  "xgboost"
))
```

### GPU Experimental Environment

| Component | Configuration