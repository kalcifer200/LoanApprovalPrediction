
import os
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix
)


# 1. Adatok betöltése

base_dir = os.path.dirname(os.path.abspath(__file__))
train_path = os.path.join(base_dir, "data", "train.csv")

df = pd.read_csv(train_path)

# ID oszlop eltávolítása
df = df.drop(columns=["id"])

# Szöveges kategóriák tisztítása
for column in ["education", "self_employed"]:
    df[column] = df[column].str.strip()

# Gyanús nulla értékek kezelése hiányzó adatként
columns_with_invalid_zeros = [
    "income_annum",
    "loan_amount",
    "loan_term"
]

for column in columns_with_invalid_zeros:
    df[column] = df[column].replace(0, float("nan"))


# 2. Bemeneti és célváltozó szétválasztása

X = df.drop(columns=["loan_status"])
y = df["loan_status"]

numeric_columns = X.select_dtypes(
    include=["number"]
).columns.tolist()

categorical_columns = X.select_dtypes(
    include=["object", "str", "string"]
).columns.tolist()


# 3. Előfeldolgozás

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_columns),
    ("categorical", categorical_pipeline, categorical_columns)
])


# 4. Tanító és validációs adatok szétválasztása

X_train, X_val, y_train, y_val = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Tanító adatok:", X_train.shape)
print("Validációs adatok:", X_val.shape)


# 5. Logistic Regression modell létrehozása

model = LogisticRegression(
    max_iter=2000,
    class_weight="balanced",
    random_state=42
)

pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", model)
])


# 6. Modell tanítása

print("\n========== LOGISTIC REGRESSION ==========")

pipeline.fit(X_train, y_train)

train_predictions = pipeline.predict(X_train)
val_predictions = pipeline.predict(X_val)


# 7. Eredmények kiértékelése

train_f1 = f1_score(
    y_train,
    train_predictions,
    average="macro"
)

accuracy = accuracy_score(y_val, val_predictions)

precision = precision_score(
    y_val,
    val_predictions,
    average="macro",
    zero_division=0
)

recall = recall_score(
    y_val,
    val_predictions,
    average="macro",
    zero_division=0
)

f1 = f1_score(
    y_val,
    val_predictions,
    average="macro",
    zero_division=0
)

balanced_accuracy = balanced_accuracy_score(
    y_val,
    val_predictions
)

print("\nTanító adatok Macro F1:", round(train_f1, 4))
print("Validációs Accuracy:", round(accuracy, 4))
print("Macro Precision:", round(precision, 4))
print("Macro Recall:", round(recall, 4))
print("Macro F1-score:", round(f1, 4))
print("Balanced Accuracy:", round(balanced_accuracy, 4))


# 8. Classification Report

print("\n========== CLASSIFICATION REPORT ==========")
print(classification_report(y_val, val_predictions))


# 9. Confusion Matrix

print("========== CONFUSION MATRIX ==========")
print(confusion_matrix(y_val, val_predictions))


# 10. Alapmodell összehasonlítás

baseline = DummyClassifier(strategy="most_frequent")

baseline.fit(X_train, y_train)

baseline_predictions = baseline.predict(X_val)

baseline_accuracy = accuracy_score(y_val, baseline_predictions)

baseline_f1 = f1_score(
    y_val,
    baseline_predictions,
    average="macro"
)

print("\n========== ALAPMODELL ==========")
print("Accuracy:", round(baseline_accuracy, 4))
print("Macro F1:", round(baseline_f1, 4))


# 11. Modell mentése

models_dir = os.path.join(base_dir, "models")
os.makedirs(models_dir, exist_ok=True)

model_path = os.path.join(models_dir, "best_model.joblib")

joblib.dump(pipeline, model_path)

print("\nModell sikeresen elmentve:", model_path)
