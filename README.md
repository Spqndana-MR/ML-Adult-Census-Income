# Adult Census ML Analytics Lab

This project turns the UCI Adult dataset into a small, reproducible ML showcase:
classification, regression, clustering, and association-rule mining. Charts are
saved as individual PNGs and combined into a presentation-ready PDF.

## Algorithms

- **Classification:** Logistic Regression, Decision Tree, K-Nearest Neighbors,
  and Random Forest predict whether income is above $50K.
- **Regression:** Linear Regression, KNN Regression, and Locally Weighted
  Regression predict hours worked per week from five other numeric attributes.
- **Clustering:** K-Means discovers four groups from numeric attributes; PCA
  provides a two-dimensional view.
- **Association mining:** frequent category-pair rules are ranked by support,
  confidence, and lift using complete category records.
- **Fairness audit:** aggregate predicted-positive, true-positive, and
  false-positive rates are compared across sex and race groups as a diagnostic.

The supplied train/test split is retained for classification. KNN classification
uses 5,000 stratified training records for practical runtime and evaluates on the
full test split. Regression reports results on a reproducible 1,500-record sample
of the supplied test split. A separate stratified 5-fold cross-validation
scorecard uses 5,000 training records. Clustering and association mining are
descriptive analysis, not predictive or causal claims.

## Run

From this directory, install dependencies and run:

```powershell
python -m pip install -r requirements.txt
python main.py
```

The script uses `dataset/adult.data` for training and `dataset/adult.test` for
testing. No separate CSV file is needed.

## Outputs

The `results` folder is populated when the script runs:

- `model_comparison.csv` — accuracy and positive-class/macro F1 metrics
- `cross_validation_metrics.csv` — 5-fold mean and standard deviation for
  accuracy and macro F1
- `regression_metrics.csv` and `regression_predictions.csv` — regression scores
  and actual/predicted work hours
- `cluster_summary.csv`, `cluster_assignments.csv`, and `clustering_metrics.csv`
  — K-Means groups, PCA coordinates, and silhouette score
- `association_rules.csv` — mined rules with support, confidence, and lift
- `fairness_metrics.csv` and `fairness_audit.png` — aggregate group metrics and
  demographic rate dot plots
- `classification_report.txt` — per-class precision, recall, and F1
- `visualization_report.pdf` — all charts combined into one report
- PNG charts for dataset overview, numeric/categorical distributions, model metrics,
  per-class scores, confusion matrices, ROC/precision-recall curves, and feature
  contributions, a readable Decision Tree diagram, regression predictions, cluster
  maps/profiles, association networks, demographic-group rate plots, and the
  cross-validation scorecard
- `project_report.md` — generated report draft with methodology, results, and
  limitations

Review the generated results and add your own interpretation before submitting
the report or presenting the work.

The figures deliberately vary by analysis: donut and treemap distributions, a
classifier radar chart, metric bubbles, prediction-flow diagrams, regression
hexbin density, cluster maps/profiles, an association network, and dot/error-bar
comparisons.

Because the Adult dataset contains demographic attributes and reflects 1994 US
census data, treat results as an educational exercise—not as current estimates or
for decisions about individuals. Associations do not imply causation.
