# Phase 2: Expanded Predictive Modeling

## Research Objective

Predict whether a historical S&P 500 constituent experiences a closing price gain of at least 1% during the next trading session using information available at the current market close.

## Dataset

The original modeling dataset contains 1,100,462 observations across 571 ticker symbols from 2016 through 2025.

Phase 2 expands the original six predictors to 30 features representing momentum, volatility, trading volume, intraday price behavior, market conditions, and cross sectional rankings.

The expanded development dataset contains 858,070 observations. After excluding observations whose targets cross partition boundaries, the training dataset contains 739,960 observations and the validation dataset contains 117,641 observations.

## Experimental Design

Training uses observations from 2016 through 2022. Validation uses observations from 2023.

The original 2024 through 2025 test results remain unchanged. Phase 2 experiments are restricted to development data and are considered exploratory because the validation period was used repeatedly for model selection.

Hyperparameter optimization uses three expanding chronological folds with evaluation years of 2020, 2021, and 2022.

Average precision is the primary model selection metric because the positive class represents approximately 24% of observations.

## Computational Environment

Phase 2 was conducted using:

- Python 3.13.12
- NVIDIA GeForce RTX 5070
- NVIDIA driver 621.40
- Driver reported CUDA compatibility version 13.5
- XGBoost 3.4.1
- Optuna 5.1.0
- Random seed 133

Direct Python dependencies are recorded in requirements-gpu.txt.

## Hyperparameter Optimization

The original six feature GPU optimization evaluated 300 trials across three chronological folds.

The expanded feature optimization evaluated 500 trials across three chronological folds, producing 1,500 model fits in approximately 25.53 minutes.

The best expanded configuration was trial 465, corresponding to Optuna trial ID 464, with a mean walk forward average precision of 0.369528.

## Model Development Results

| Model | Validation Average Precision |
| --- | ---: |
| Random ranking reference | 0.239695 |
| Logistic regression | 0.297186 |
| Random forest | 0.298900 |
| Original XGBoost | 0.299104 |
| GPU optimized six feature XGBoost | 0.298588 |
| Expanded untuned XGBoost | 0.308611 |
| Expanded optimized XGBoost | 0.309162 |
| Selected 25 feature XGBoost | 0.310562 |
| Best ensemble | 0.310645 |

The controlled feature comparison indicates that expanding the predictor set contributed more to validation performance than additional hyperparameter optimization.

The selected 25 feature model provides nearly identical average precision to the best ensemble while maintaining a simpler model structure.

## Feature Ablation

Removing volatility features reduced average precision by 6.67% relative to the full expanded model. Removing other feature groups produced substantially smaller changes.

The volatility only model achieved an average precision of 0.309408 using eight features.

These findings suggest that historical price variability provides the strongest predictive information among the feature groups examined.

Feature importance represents normalized average split gain and should not be interpreted as causal importance.

## Probability Calibration

Platt scaling and isotonic regression were compared using chronological calibration and evaluation partitions within 2023.

The calibration partition contains 57,889 observations from January through June. The evaluation partition contains 59,279 observations from July through December.

Platt scaling was selected based on its Brier score, logarithmic loss, preservation of ranking performance, and avoidance of extreme probability estimates.

Expected calibration error decreased from 0.012699 to 0.004975 after Platt scaling.

## Prediction Confidence

Calibrated probabilities represent estimated event probabilities rather than guarantees or statistical confidence intervals.

During the second half of 2023, the overall positive event frequency was 22.12%.

Selecting approximately the highest ranked 1% of available stocks each day produced an observed positive event frequency of 36.16%, representing a lift of approximately 1.63 relative to the overall event frequency.

Global retrospective rankings are reported separately from daily stock selection because global rankings require knowledge of the complete evaluation period.

## Research Limitations

Historical price availability is incomplete, particularly for former index constituents. Historical membership reconstruction reduces but does not eliminate survivorship bias.

Ticker recovery mappings and selected price quality exclusions contain assumptions that have not been independently verified against comprehensive historical exchange records.

Phase 2 results are exploratory validation findings rather than independent test results.

Repeated model selection using the same validation period may produce optimistic performance estimates.

Observations across stocks and trading dates are not statistically independent.

Differences between competing models have not been established as statistically significant.

The prediction target measures the probability of a positive price movement exceeding a specified threshold. It does not measure expected investment returns, transaction costs, downside risk, or trading profitability.

## Visualization Standards

Figures use a colorblind friendly palette, muted comparison groups, descriptive titles, and direct annotations to emphasize important findings.

The final report must include numbered figure captions, explicit references to every figure, and table captions placed above their corresponding tables.

Results should be presented as a cohesive narrative centered on the research question, data quality, predictive relationships, and limitations.
