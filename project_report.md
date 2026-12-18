# Adult Census ML Analytics Showcase

## Problem definition and objectives
This project uses demographic and employment-related census attributes to classify whether annual income is above $50,000. The objectives are to prepare the data, compare supervised classifiers, model work hours as a continuous target, discover numeric clusters, and mine category associations.

## Dataset selection
The UCI Adult (Census Income) dataset is a labeled binary-classification dataset with 14 input attributes. It was selected because it represents a business/social-science analytics problem and provides separate training and test files. The records come from the 1994 US Census; results should not be treated as current population estimates or used to make decisions about individuals.

The cleaned training file contains 32,561 records and the test file contains 16,281 records. In the training features, missing values were found in: `workclass` (1836), `occupation` (1843), `native_country` (583).

## Preprocessing and feature engineering
- `?` values are interpreted as missing values.
- Missing numeric values are filled with the training median; missing categorical values are filled with the training mode.
- Numeric features are standardized for Logistic Regression.
- Categorical features are one-hot encoded; unseen test categories are ignored safely.
- The supplied train/test split is retained. Preprocessing is inside each model pipeline, so imputers and encoders are fitted only on training data.
- All 14 input features are retained; target income is excluded from the predictors.

## Algorithms
- **Logistic Regression:** a linear classification baseline that is interpretable and works well with encoded features.
- **Decision Tree:** a nonlinear model that can capture feature interactions. Its depth and minimum leaf size are limited to reduce overfitting.
- **KNN Classifier:** classifies records by the labels of their 15 nearest neighbors; it is trained on a stratified subset to control computation.
- **Random Forest:** combines many depth-limited decision trees to model nonlinear patterns and interactions.
- **Linear Regression, KNN Regression, and Locally Weighted Regression:** predict hours worked per week using five non-target numeric attributes. Locally weighted regression fits a weighted local linear model around each query.
- **K-Means:** groups records into four numeric-feature segments; PCA is used only to visualize the clusters in two dimensions.
- **Association-rule mining:** finds frequent category pairs and ranks directed rules on complete category records using support, confidence, and lift.
- Logistic Regression, Decision Tree, and Random Forest account for unequal class frequencies with class weighting; KNN uses distance weighting.

## Evaluation and results
Accuracy is reported together with precision, recall and F1 for the positive `>50K` class. Macro F1 gives both classes equal weight. The confusion matrices show the number of correct and incorrect predictions.

| Model | Accuracy | Precision (>50K) | Recall (>50K) | F1 (>50K) | Macro F1 |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.8065 | 0.5602 | 0.8409 | 0.6724 | 0.7675 |
| Decision Tree | 0.8036 | 0.5549 | 0.8531 | 0.6724 | 0.7661 |
| KNN Classifier | 0.8312 | 0.6669 | 0.5699 | 0.6146 | 0.7533 |
| Random Forest | 0.8087 | 0.5614 | 0.8695 | 0.6822 | 0.7727 |

A stratified 5-fold cross-validation check on 5,000 training records reports fold means and standard deviations; the supplied test split remains the final held-out evaluation.

| Model | Accuracy (mean ± SD) | Macro F1 (mean ± SD) |
|---|---:|---:|
| Logistic Regression | 0.800 ± 0.008 | 0.762 ± 0.008 |
| Decision Tree | 0.769 ± 0.017 | 0.726 ± 0.016 |
| KNN Classifier | 0.830 ± 0.007 | 0.754 ± 0.010 |
| Random Forest | 0.806 ± 0.013 | 0.767 ± 0.014 |

The regression comparison uses MAE, RMSE, and R² on a reproducible sample from the supplied test split. Classification uses the full supplied test split. The KNN classifier uses 5,000 stratified training records and evaluates against the full test split.

| Regression model | MAE (hours) | RMSE (hours) | R² |
|---|---:|---:|---:|
| Linear Regression | 7.915 | 12.226 | 0.029 |
| KNN Regressor | 8.313 | 12.084 | 0.051 |
| Locally Weighted Regression | 7.847 | 11.591 | 0.127 |

The four-cluster K-Means silhouette score on its sampled feature set is 0.208. Association mining returned 15 directed rules on complete category records above its support/confidence thresholds. These are descriptive patterns, not causal findings.

An exploratory fairness audit reports predicted-positive, true-positive, and false-positive rates by sex and race for each classifier (race: 5, sex: 2 groups). These aggregate comparisons are diagnostic only; they do not establish that a model is fair or appropriate for consequential decisions.

Using positive-class F1 as the selection criterion, **Random Forest** performed best in this run. Select a final model based on the metric that best matches the project objective, not accuracy alone.

All charts are saved individually as PNG files and bundled in `visualization_report.pdf` in the results folder. They cover class balance, missing values, feature distributions, model metrics, per-class scores, prediction-flow diagrams, ROC/precision-recall curves, feature contributions, regression density plots and score dots, cluster maps and profiles, an association network, a readable Decision Tree diagram, demographic-group rate plots, and cross-validation intervals. The chart forms are chosen to suit each analysis rather than repeating one chart type.

## Limitations and conclusion
The data is historical and US-specific, and observed associations do not show causation. Census attributes can also encode social and demographic biases. The models are for this academic comparison only, not for employment, lending, or other consequential decisions. This experiment demonstrates classification, regression, clustering, and association mining; further work could include larger cross-validation runs, systematic hyperparameter tuning, and feature analysis. Regression, clustering, and association mining are exploratory examples; sensitive attributes make fairness review essential.

## Tools
Python, pandas, scikit-learn, and Matplotlib.
