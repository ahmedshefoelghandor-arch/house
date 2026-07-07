"""
House Price Prediction App
---------------------------
Run locally with:
    pip install -r app_requirements.txt
    streamlit run app.py

It loads the trained model (house_price_model.joblib) which was fit and
evaluated honestly (held-out validation + cross-validation, R2 ~0.91,
see house_honest.ipynb for the full evaluation).
"""
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st

MODEL_PATH = "house_price_model.joblib"
DEFAULTS_PATH = "feature_defaults.json"

st.set_page_config(page_title="House Price Predictor", page_icon="🏠", layout="centered")


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_defaults():
    with open(DEFAULTS_PATH) as f:
        return json.load(f)


def engineer_features(row: dict) -> dict:
    """Same feature engineering used during training - keeps the app consistent
    with the model, so predictions are computed the same way as in the notebook."""
    row = dict(row)
    row["TotalSF"] = (row.get("TotalBsmtSF", 0) or 0) + (row.get("1stFlrSF", 0) or 0) + (row.get("2ndFlrSF", 0) or 0)
    row["HouseAge"] = max(0, row.get("YrSold", 2010) - row.get("YearBuilt", 2010))
    row["RemodAge"] = max(0, row.get("YrSold", 2010) - row.get("YearRemodAdd", 2010))
    row["TotalBath"] = (row.get("FullBath", 0) or 0) + 0.5 * (row.get("HalfBath", 0) or 0) + \
                       (row.get("BsmtFullBath", 0) or 0) + 0.5 * (row.get("BsmtHalfBath", 0) or 0)
    row["TotalPorchSF"] = sum(row.get(c, 0) or 0 for c in
                               ["OpenPorchSF", "EnclosedPorch", "3SsnPorch", "ScreenPorch", "WoodDeckSF"])
    row["HasPool"] = int((row.get("PoolArea", 0) or 0) > 0)
    row["HasGarage"] = int((row.get("GarageArea", 0) or 0) > 0)
    row["HasBsmt"] = int((row.get("TotalBsmtSF", 0) or 0) > 0)
    row["HasFireplace"] = int((row.get("Fireplaces", 0) or 0) > 0)
    return row


st.title("🏠 House Price Predictor")
st.caption("Ames, Iowa house price estimator — trained with a tuned XGBoost model "
           "(honest validation R² ≈ 0.91, RMSE ≈ $25,900, MAE ≈ $15,300).")

model = load_model()
defaults = load_defaults()

st.subheader("Key house details")
col1, col2 = st.columns(2)

with col1:
    overall_qual = st.slider("Overall Quality (1=Poor, 10=Excellent)", 1, 10, 6)
    gr_liv_area = st.number_input("Above-grade living area (sq ft)", 300, 6000, 1500)
    total_bsmt_sf = st.number_input("Total basement area (sq ft)", 0, 6000, 800)
    first_flr_sf = st.number_input("1st floor area (sq ft)", 300, 4000, 1000)
    second_flr_sf = st.number_input("2nd floor area (sq ft)", 0, 3000, 0)
    lot_area = st.number_input("Lot area (sq ft)", 1000, 50000, 9500)
    year_built = st.number_input("Year built", 1870, 2024, 1975)
    year_remod = st.number_input("Year remodeled (= year built if none)", 1870, 2024, 1995)

with col2:
    full_bath = st.number_input("Full bathrooms (above grade)", 0, 4, 2)
    half_bath = st.number_input("Half bathrooms (above grade)", 0, 3, 0)
    bedroom = st.number_input("Bedrooms (above grade)", 0, 10, 3)
    garage_cars = st.number_input("Garage capacity (cars)", 0, 5, 2)
    garage_area = st.number_input("Garage area (sq ft)", 0, 1500, 480)
    fireplaces = st.number_input("Fireplaces", 0, 4, 1)
    neighborhood = st.selectbox("Neighborhood", sorted([
        "CollgCr", "Veenker", "Crawfor", "NoRidge", "Mitchel", "Somerst", "NWAmes",
        "OldTown", "BrkSide", "Sawyer", "NridgHt", "NAmes", "SawyerW", "IDOTRR",
        "MeadowV", "Edwards", "Timber", "Gilbert", "StoneBr", "ClearCr", "NPkVill",
        "Blmngtn", "BrDale", "SWISU", "Blueste"
    ]))
    house_style = st.selectbox("House style", [
        "1Story", "2Story", "1.5Fin", "1.5Unf", "SFoyer", "SLvl", "2.5Fin", "2.5Unf"
    ])
    ms_zoning = st.selectbox("Zoning", ["RL", "RM", "FV", "RH", "C (all)"])

if st.button("Predict price", type="primary"):
    row = dict(defaults)  # start from median/mode defaults for the other ~70 columns
    row.update({
        "OverallQual": overall_qual,
        "GrLivArea": gr_liv_area,
        "TotalBsmtSF": total_bsmt_sf,
        "1stFlrSF": first_flr_sf,
        "2ndFlrSF": second_flr_sf,
        "LotArea": lot_area,
        "YearBuilt": year_built,
        "YearRemodAdd": year_remod,
        "FullBath": full_bath,
        "HalfBath": half_bath,
        "BedroomAbvGr": bedroom,
        "GarageCars": garage_cars,
        "GarageArea": garage_area,
        "Fireplaces": fireplaces,
        "Neighborhood": neighborhood,
        "HouseStyle": house_style,
        "MSZoning": ms_zoning,
    })
    row = engineer_features(row)

    X_input = pd.DataFrame([row])
    pred_log = model.predict(X_input)[0]
    pred_price = np.expm1(pred_log)

    st.success(f"### Estimated sale price: ${pred_price:,.0f}")
    st.caption("This is a point estimate from a tree-based model; real sale prices vary "
               "with local market conditions not captured here.")

st.divider()
st.caption("Model: tuned XGBoost regressor · Evaluation: honest held-out validation + 5-fold CV "
           "· See `house_honest.ipynb` for the full training and evaluation pipeline.")
