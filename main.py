import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


REQUIRED_COLUMNS = {
    "customerID",
    "Churn",
    "TotalCharges",
    "MonthlyCharges",
    "Contract",
    "tenure",
}


def build_preprocessor(numeric_columns, categorical_columns):
    """Build preprocessing that is fitted only on the training partition."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_columns),
            ("categorical", categorical_pipeline, categorical_columns),
        ]
    )


def load_dataset(file_path):
    df = pd.read_csv(file_path)
    missing_columns = REQUIRED_COLUMNS.difference(df.columns)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"Dataset is missing required columns: {missing}")
    if df.empty:
        raise ValueError("Dataset contains no rows.")

    # Blank TotalCharges values become NaN; the imputer learns its median
    # from the training data inside the model pipeline.
    df = df.drop(columns=["customerID"]).copy()
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    target = df.pop("Churn").map({"No": 0, "Yes": 1})
    if target.isna().any():
        raise ValueError("Churn must contain only 'Yes' and 'No' values.")
    if target.nunique() != 2:
        raise ValueError("Churn must contain both classes: 'Yes' and 'No'.")
    return df, target.astype(int)


def show_exploratory_plots(df, target):
    plot_data = df.copy()
    plot_data["Churn"] = target.map({0: "No", 1: "Yes"})

    sns.countplot(x="Churn", data=plot_data)
    plt.title("Churn Distribution")
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(6, 4))
    sns.countplot(data=plot_data, x="Contract", hue="Churn")
    plt.title("Contract Type vs Churn")
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(8, 4))
    sns.histplot(
        data=plot_data,
        x="tenure",
        hue="Churn",
        multiple="stack",
        bins=30,
    )
    plt.title("Tenure Distribution by Churn")
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(8, 4))
    sns.boxplot(data=plot_data, x="Churn", y="MonthlyCharges")
    plt.title("Monthly Charges by Churn")
    plt.tight_layout()
    plt.show()


def main():
    parser = argparse.ArgumentParser(
        description="Train Telco churn classifiers without preprocessing leakage."
    )
    parser.add_argument(
        "--csv",
        default="WA_Fn-UseC_-Telco-Customer-Churn.csv",
        help="Path to the Telco churn CSV",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Skip exploratory plots (useful in headless environments).",
    )
    args = parser.parse_args()

    X, y = load_dataset(args.csv)
    print(f"Dataset shape: {X.shape}")
    print(f"Churn distribution (%):\n{y.value_counts(normalize=True).mul(100)}")

    if not args.no_plots:
        show_exploratory_plots(X, y)

    # Split raw features first. Imputation, scaling and encoding are learned
    # separately inside each estimator using only X_train.
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    numeric_columns = X_train.select_dtypes(include=np.number).columns.tolist()
    categorical_columns = X_train.select_dtypes(exclude=np.number).columns.tolist()
    if not numeric_columns and not categorical_columns:
        raise ValueError("Dataset contains no usable feature columns.")

    logistic_model = Pipeline(
        steps=[
            (
                "preprocessor",
                build_preprocessor(numeric_columns, categorical_columns),
            ),
            ("classifier", LogisticRegression(max_iter=7000)),
        ]
    )
    logistic_model.fit(X_train, y_train)
    logistic_predictions = logistic_model.predict(X_test)

    print("\nLogistic regression confusion matrix:")
    print(confusion_matrix(y_test, logistic_predictions))
    print("\nLogistic regression classification report:")
    print(classification_report(y_test, logistic_predictions, zero_division=0))

    feature_names = logistic_model.named_steps[
        "preprocessor"
    ].get_feature_names_out()
    coefficients = logistic_model.named_steps["classifier"].coef_[0]
    feature_importance = pd.DataFrame(
        {
            "feature": feature_names,
            "coefficient": coefficients,
            "absolute_coefficient": np.abs(coefficients),
        }
    ).sort_values("absolute_coefficient", ascending=False)
    print("\nTop 15 logistic regression coefficients:")
    print(feature_importance.head(15).to_string(index=False))

    random_forest = Pipeline(
        steps=[
            (
                "preprocessor",
                build_preprocessor(numeric_columns, categorical_columns),
            ),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=200,
                    random_state=42,
                    class_weight="balanced",
                ),
            ),
        ]
    )
    random_forest.fit(X_train, y_train)
    forest_predictions = random_forest.predict(X_test)
    print("\nRandom forest classification report:")
    print(classification_report(y_test, forest_predictions, zero_division=0))


if __name__ == "__main__":
    main()
