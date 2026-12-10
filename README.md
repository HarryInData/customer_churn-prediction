# Customer churn prediction

An exploratory Telco customer churn classification experiment comparing logistic regression and a class-balanced random forest.

## Run locally

1. Create a Python virtual environment (`python -m venv .venv`) and activate it.
2. Install dependencies: `python -m pip install pandas numpy matplotlib seaborn scikit-learn joblib`.
3. Obtain the Telco Customer Churn CSV (`WA_Fn-UseC_-Telco-Customer-Churn.csv`) from an authorized dataset source. The dataset is not supplied by the training script.
4. Run `python main.py --csv /path/to/dataset.csv` (quote paths containing spaces). If the CSV has the default filename and is in the working directory, `python main.py` also works. Use `python main.py --help` to inspect the argument. Close each plot window to continue.

The script expects columns including `customerID`, `Churn` (Yes/No), `TotalCharges`, `MonthlyCharges`, `Contract`, and `tenure`.

## Evaluation

The script uses a stratified 80/20 split with random seed 42. It prints a confusion matrix and classification report for logistic regression and a classification report for random forest. Compare churn-class precision, recall and F1 rather than accuracy alone. The positive class is churn (`Yes` = 1).

## Known limitations and next steps

- Median imputation and dummy encoding currently happen before the split. Move learned preprocessing into a scikit-learn pipeline fitted only on training data to prevent test-data leakage.
- Scale numeric features for logistic regression before interpreting coefficient magnitudes.
- Make plotting optional for headless environments.
- Use cross-validation on training data for model selection; reserve the test set for final evaluation.

No benchmark scores are claimed here; results depend on the dataset and environment.
