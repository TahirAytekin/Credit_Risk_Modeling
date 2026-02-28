import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

pd.set_option("display.max_columns", None)
sns.set_style("whitegrid")

# ===============================
# DATA OKUMA & İNCELEME
# ===============================

df = pd.read_csv("german_credit_data.csv")

print("HEAD:")
print(df.head(), "\n")

print("AGE DESCRIBE:")
print(df["Age"].describe(), "\n")

print("RISK COUNTS:")
print(df["Risk"].value_counts(), "\n")

print("SHAPE:")
print(df.shape, "\n")

print("INFO:")
df.info()
print("\n")

print("DESCRIBE ALL:")
print(df.describe(include="all").T, "\n")

print("JOB UNIQUE:")
print(df["Job"].unique(), "\n")

print("DUPLICATED ROWS:")
print(df.duplicated().sum(), "\n")

# ===============================
# DATA CLEANING
# ===============================

df = df.dropna().reset_index(drop=True)

print("NULL COUNTS:")
print(df.isnull().sum(), "\n")

df.drop(columns="Unnamed: 0", inplace=True)

print("COLUMNS:")
print(df.columns, "\n")

# ===============================
# GÖRSELLEŞTİRME
# ===============================

df[["Age", "Credit amount", "Duration"]].hist(
    bins=20, edgecolor="black", figsize=(10, 5)
)
plt.suptitle("Distribution of Numerical Features", fontsize=14)
plt.show()

plt.figure(figsize=(20, 5))
for i, col in enumerate(["Age", "Credit amount", "Duration"]):
    plt.subplot(1, 3, i + 1)
    sns.boxplot(y=df[col])
    plt.title(col)

plt.tight_layout()
plt.show()

print("DURATION >= 60:")
print(df.query("Duration >= 60"), "\n")

# ===============================
# FEATURE & TARGET
# ===============================

features = [
    "Age", "Sex", "Job", "Housing", "Saving accounts",
    "Checking account", "Credit amount", "Duration", "Purpose"
]
target = "Risk"

df_model = df[features + [target]].copy()

print("DF_MODEL HEAD:")
print(df_model.head())

# ===============================
# LABEL ENCODING
# ===============================

from sklearn.preprocessing import LabelEncoder
import joblib

# Kategorik sütunlar (target hariç)
cat_cols = df_model.select_dtypes(include="object").columns
if "Risk" in cat_cols:
    cat_cols = cat_cols.drop("Risk")

le_dict = {}

for col in cat_cols:
    le = LabelEncoder()
    df_model[col] = le.fit_transform(df_model[col])
    le_dict[col] = le
    joblib.dump(le, f"{col}_encoder.pkl")

# Target encoding
le_target = LabelEncoder()
df_model["Risk"] = le_target.fit_transform(df_model["Risk"])
joblib.dump(le_target, "Risk_encoder.pkl")

print(df_model["Risk"].value_counts())

# ===============================
# TRAIN / TEST SPLIT
# ===============================

from sklearn.model_selection import train_test_split

X = df_model.drop(target, axis=1)
y = df_model[target]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=1
)

# ===============================
# MODEL TRAINING
# ===============================

from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import GridSearchCV

def train_model(model, param_grid, X_train, y_train, X_test, y_test):
    grid = GridSearchCV(
        model,
        param_grid,
        cv=5,
        scoring="accuracy",
        n_jobs=-1
    )
    grid.fit(X_train, y_train)
    best_model = grid.best_estimator_
    y_pred = best_model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    return best_model, acc, grid.best_params_

# ===============================
# DECISION TREE
# ===============================

dt = DecisionTreeClassifier(
    random_state=1,
    class_weight="balanced"
)

dt_param_grid = {
    "max_depth": [3, 5, 7, 10, None],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 4]
}

best_dt, acc_dt, params_dt = train_model(
    dt, dt_param_grid, X_train, y_train, X_test, y_test
)

print("Decision Tree Accuracy:", acc_dt)
print("Best parameters:", params_dt)

# ===============================
# RANDOM FOREST
# ===============================

rf = RandomForestClassifier(
    random_state=1,
    class_weight="balanced",
    n_jobs=-1
)

rf_param_grid = {
    "n_estimators": [100, 200],
    "max_depth": [5, 7, 10, None],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 4]
}

best_rf, acc_rf, params_rf = train_model(
    rf, rf_param_grid, X_train, y_train, X_test, y_test
)

print("Random Forest Accuracy:", acc_rf)
print("Best Params:", params_rf)

# ===============================
# EXTRA TREES
# ===============================

et = ExtraTreesClassifier(
    random_state=1,
    class_weight="balanced",
    n_jobs=-1
)

et_param_grid = {
    "n_estimators": [100, 200],
    "max_depth": [5, 7, 10, None],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 4]
}

best_et, acc_et, params_et = train_model(
    et, et_param_grid, X_train, y_train, X_test, y_test
)

print("Extra Trees Accuracy:", acc_et)
print("Best Params:", params_et)

# ===============================
# XGBOOST
# ===============================

scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

xgb = XGBClassifier(
    random_state=1,
    scale_pos_weight=scale_pos_weight,
    eval_metric="logloss"
)

xgb_param_grid = {
    "n_estimators": [100, 200],
    "max_depth": [3, 5, 7],
    "learning_rate": [0.01, 0.1, 0.2],
    "subsample": [0.7, 1],
    "colsample_bytree": [0.7, 1]
}

best_xgb, acc_xgb, params_xgb = train_model(
    xgb, xgb_param_grid, X_train, y_train, X_test, y_test
)

print("XGBoost Accuracy:", acc_xgb)
print("Best Params:", params_xgb)

# ===============================
# MODEL KAYDETME
# ===============================

joblib.dump(best_et, "extra_trees_credit_model.pkl")





















