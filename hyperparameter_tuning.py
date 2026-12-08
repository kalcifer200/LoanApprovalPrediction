
import os
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression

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


# 3. Tanító és validációs adatok szétválasztása

X_train, X_val, y_train, y_val = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# 4. Numerikus és kategorikus oszlopok meghatározása

numeric_columns = X.select_dtypes(
    include=["number"]
).columns.tolist()

categorical_columns = X.select_dtypes(
    include=["object", "str", "string"]
).columns.tolist()


# 5. Előfeldolgozás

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


# 6. Teljes Pipeline létrehozása

pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(
        max_iter=5000,
        random_state=42
    ))
])


# 7. Vizsgálandó paraméterek

param_grid = {
    "classifier__C": [0.01, 0.1, 1, 10, 100],
    "classifier__class_weight": [None, "balanced"],
    "classifier__solver": ["lbfgs", "liblinear"]
}


# 8. Keresztvalidáció beállítása

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


# 9. GridSearchCV

grid_search = GridSearchCV(
    estimator=pipeline,
    param_grid=param_grid,
    scoring="f1_macro",
    cv=cv,
    n_jobs=-1,
    verbose=2,
    refit=True
)

print("\n========== HYPERPARAMETER TUNING ==========")
print("Paraméterkombinációk száma:", 20)
print("Keresztvalidáció: 5-fold")
print("Optimalizált metrika: Macro F1")

grid_search.fit(X_train, y_train)


# 10. Legjobb paraméterek

print("\n========== LEGJOBB PARAMÉTEREK ==========")

print("Legjobb paraméterek:")
print(grid_search.best_params_)

print(
    "Legjobb keresztvalidációs Macro F1:",
    round(grid_search.best_score_, 4)
)


# 11. Legjobb modell kiértékelése

best_pipeline = grid_search.best_estimator_

val_predictions = best_pipeline.predict(X_val)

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


# 12. Eredmények kiírása

print("\n========== VALIDÁCIÓS EREDMÉNYEK ==========")

print("Accuracy:", round(accuracy, 4))
print("Macro Precision:", round(precision, 4))
print("Macro Recall:", round(recall, 4))
print("Macro F1:", round(f1, 4))
print("Balanced Accuracy:", round(balanced_accuracy, 4))

print("\n========== CLASSIFICATION REPORT ==========")
print(classification_report(y_val, val_predictions))

print("========== CONFUSION MATRIX ==========")
print(confusion_matrix(y_val, val_predictions))


# 13. Legjobb modell mentése

models_dir = os.path.join(base_dir, "models")
os.makedirs(models_dir, exist_ok=True)

model_path = os.path.join(models_dir, "best_model.joblib")

joblib.dump(best_pipeline, model_path)

print("\nFinomhangolt modell sikeresen elmentve:")
print(model_path)
