
import streamlit as st
import pandas as pd
import joblib
import os

# Oldal beállításai
st.set_page_config(
    page_title="Loan Approval Predictor",
    page_icon="🏦",
    layout="centered"
)

# Modell betöltése
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "best_model.joblib")

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

model = load_model()

# A modell által elvárt oszlopok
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

# Cím
st.title("🏦 Loan Approval Predictor")
st.write(
    "Hiteljóváhagyás előrejelzése Machine Learning segítségével"
)

st.divider()

# Űrlap
with st.form("loan_form"):

    # Személyes adatok
    st.subheader("Személyes adatok")

    col1, col2 = st.columns(2)

    with col1:
        no_of_dependents = st.number_input(
            "Eltartottak száma",
            min_value=0,
            step=1
        )

        education = st.selectbox(
            "Iskolai végzettség",
            ["Graduate", "Not Graduate"],
            format_func=lambda x: (
                "Diplomás" if x == "Graduate"
                else "Nem diplomás"
            )
        )

    with col2:
        self_employed = st.selectbox(
            "Önfoglalkoztató?",
            ["Yes", "No"],
            format_func=lambda x: (
                "Igen" if x == "Yes" else "Nem"
            )
        )

    st.divider()

    # Hiteladatok
    st.subheader("Hiteladatok")

    col1, col2 = st.columns(2)

    with col1:
        income_annum = st.number_input(
            "Éves jövedelem",
            min_value=0.0,
            step=100000.0
        )

        loan_amount = st.number_input(
            "Igényelt hitel összege",
            min_value=0.0,
            step=100000.0
        )

    with col2:
        loan_term = st.number_input(
            "Hitel futamideje (év)",
            min_value=0.0,
            step=1.0
        )

        cibil_score = st.number_input(
            "CIBIL pontszám",
            min_value=0.0,
            step=1.0
        )

    st.divider()

    # Vagyoni adatok
    st.subheader("Vagyoni adatok")

    col1, col2 = st.columns(2)

    with col1:
        residential_assets = st.number_input(
            "Lakóingatlan értéke",
            min_value=0.0,
            step=100000.0
        )

        commercial_assets = st.number_input(
            "Kereskedelmi ingatlanok értéke",
            min_value=0.0,
            step=100000.0
        )

    with col2:
        luxury_assets = st.number_input(
            "Luxuscikkek értéke",
            min_value=0.0,
            step=100000.0
        )

        bank_assets = st.number_input(
            "Banki vagyon értéke",
            min_value=0.0,
            step=100000.0
        )

    st.divider()

    submitted = st.form_submit_button(
        "Hitelkérelem elemzése",
        use_container_width=True
    )


# Előrejelzés
if submitted:

    try:
        input_data = {
            "no_of_dependents": int(no_of_dependents),
            "education": education,
            "self_employed": self_employed,
            "income_annum": income_annum,
            "loan_amount": loan_amount,
            "loan_term": loan_term,
            "cibil_score": cibil_score,
            "residential_assets_value": residential_assets,
            "commercial_assets_value": commercial_assets,
            "luxury_assets_value": luxury_assets,
            "bank_asset_value": bank_assets
        }

        # DataFrame létrehozása
        input_df = pd.DataFrame(
            [input_data],
            columns=FEATURE_COLUMNS
        )

        # Előrejelzés
        result = model.predict(input_df)[0]

        st.divider()
        st.subheader("Előrejelzés eredménye")

        # Az eredeti Flask logika megtartása
        if result == 1:
            st.success(
                "A modell szerint a hitel jóváhagyható. ✅"
            )
        else:
            st.error(
                "A modell szerint a hitel elutasítható. ❌"
            )

    except Exception as e:
        st.error(
            f"Hiba történt az előrejelzés során: {e}"
        )


# Lábléc
st.divider()

st.caption(
    "Machine Learning projekt – Loan Approval Prediction"
)
