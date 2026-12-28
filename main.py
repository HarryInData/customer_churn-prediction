import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.ensemble import RandomForestClassifier
import argparse

parser = argparse.ArgumentParser(description="Train Telco churn classifiers.")
parser.add_argument("--csv", default="WA_Fn-UseC_-Telco-Customer-Churn.csv", help="Path to the Telco churn CSV")
parser.add_argument("--no-plots", action="store_true", help="Skip exploratory plots for headless runs")
args = parser.parse_args()
file_path = args.csv
df = pd.read_csv(file_path)
print(df.head(10))  # top 10 data shown
print(df.columns)  # it will show all the columns in the dataset
print(df.shape)
print(df.info())  # data types + non-null counts
print(df.isnull().sum())  # missing values per column
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
print(df["Churn"].value_counts())  # count the churn value
print(df["Churn"].value_counts(normalize=True) * 100)  # percentages for churn yes or no

if not args.no_plots:
    sns.countplot(x="Churn", data=df)
    plt.title("Churn Distribution")
    plt.show()

    plt.figure(figsize=(6, 4))
    sns.countplot(data=df, x="Contract", hue="Churn")
    plt.title("Contract Type vs Churn")
    plt.xticks(rotation=15)
    plt.show()

    # Tenure distribution by churn
    plt.figure(figsize=(8, 4))
    sns.histplot(data=df, x="tenure", hue="Churn", multiple="stack", bins=30)
    plt.title("Tenure distribution by Churn")
    plt.show()

    plt.figure(figsize=(8, 4))
    sns.boxplot(data=df, x="Churn", y="MonthlyCharges")
    plt.title("Monthly Charges by Churn")
    plt.show()

# Drop ID column (not useful for prediction)
df = df.drop("customerID", axis=1)
df["Churn"] = df["Churn"].map({"No": 0, "Yes": 1})
print(df["Churn"].value_counts())

X = df.drop("Churn", axis=1)
y = df["Churn"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y,
)

numeric = X_train.select_dtypes(include="number").columns.tolist()
categorical = X_train.select_dtypes(exclude="number").columns.tolist()


def preprocessing():
    return ColumnTransformer(
        [
            (
                "numeric",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler()),
                    ]
                ),
                numeric,
            ),
            (
                "categorical",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="most_frequent")),
                        ("encode", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical,
            ),
        ]
    )


model = Pipeline(
    [
        ("preprocess", preprocessing()),
        ("classifier", LogisticRegression(max_iter=7000)),
    ]
)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("Confusion matrix:")
print(confusion_matrix(y_test, y_pred))

print("Classification report:")
print(classification_report(y_test, y_pred))


feature_names = model.named_steps["preprocess"].get_feature_names_out()
coeffs = model.named_steps["classifier"].coef_[0]

feature_importance = pd.DataFrame(
    {"feature": feature_names, "coef": coeffs, "abs_coef": np.abs(coeffs)}
).sort_values("abs_coef", ascending=False)

print(feature_importance.head(15))

rf = Pipeline(
    [
        ("preprocess", preprocessing()),
        (
            "classifier",
            RandomForestClassifier(
                n_estimators=200, random_state=42, class_weight="balanced"
            ),
        ),
    ]
)
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)

print(classification_report(y_test, y_pred_rf))
