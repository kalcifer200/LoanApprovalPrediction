
from flask import Flask, render_template, request
import pandas as pd
import joblib
import os

app = Flask(__name__)

# A betanított modell betöltése
MODEL_PATH = os.path.join("models", "best_model.joblib")
model = joblib.load(MODEL_PATH)

# A modell által elvárt bemeneti oszlopok
FEATURE_COLUMNS = [
    "no_of_dependents",
    "education",
    "self_employed",
    "income_annum",
    "loan_amount",
    "loan_term",
    "cibil_score",
    "residential_assets_value",
    "commercial_assets_value",
    "luxury_assets_value",
    "bank_asset_value"
]


@app.route("/", methods=["GET", "POST"])
def index():

    prediction = None
    error = None

    if request.method == "POST":
        try:
            # Felhasználói adatok beolvasása
            input_data = {
                "no_of_dependents": int(request.form["no_of_dependents"]),
                "education": request.form["education"].strip(),
                "self_employed": request.form["self_employed"].strip(),
                "income_annum": float(request.form["income_annum"]),
                "loan_amount": float(request.form["loan_amount"]),
                "loan_term": float(request.form["loan_term"]),
                "cibil_score": float(request.form["cibil_score"]),
                "residential_assets_value": float(request.form["residential_assets_value"]),
                "commercial_assets_value": float(request.form["commercial_assets_value"]),
                "luxury_assets_value": float(request.form["luxury_assets_value"]),
                "bank_asset_value": float(request.form["bank_asset_value"])
            }

            # Negatív értékek ellenőrzése
            numeric_values = [
                value for key, value in input_data.items()
                if key not in ["education", "self_employed"]
            ]

            if any(value < 0 for value in numeric_values):
                raise ValueError("Negatív érték nem adható meg!")

            if input_data["education"] not in ["Graduate", "Not Graduate"]:
                raise ValueError("Érvénytelen végzettség!")

            if input_data["self_employed"] not in ["Yes", "No"]:
                raise ValueError("Érvénytelen foglalkoztatási érték!")

            # DataFrame létrehozása a modell számára
            input_df = pd.DataFrame(
                [input_data],
                columns=FEATURE_COLUMNS
            )

            # Előrejelzés
            result = int(model.predict(input_df)[0])

            if result == 1:
                prediction = "A modell szerint a hitel jóváhagyható."
            else:
                prediction = "A modell szerint a hitel elutasítható."

        except ValueError as e:
            error = str(e)

        except Exception as e:
            error = f"Hiba történt az előrejelzés során: {e}"

    return render_template(
        "index.html",
        prediction=prediction,
        error=error
    )


if __name__ == "__main__":
    app.run(debug=True)