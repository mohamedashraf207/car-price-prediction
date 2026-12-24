from pathlib import Path

import pandas as pd
import streamlit as st

from model.predict import inference

st.set_page_config(page_title="Car Price Predictor", page_icon="🚗")

# Typical test-set error of the model (median % error), used for the price range
TYPICAL_ERROR = 0.20
DATA_PATH = Path(__file__).parent / "data" / "cardekho_dataset.csv"


@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


df = load_data()

st.title("🚗 Used Car Price Predictor")
st.write("Enter the car's details to estimate its market price. "
         "The model was trained on Indian used-car listings, so prices are in INR.")

# ---- Car identity
st.subheader("Car")
col1, col2 = st.columns(2)
brands = sorted(df["brand"].unique())
brand = col1.selectbox("Brand", brands, index=brands.index("Maruti") if "Maruti" in brands else 0)
models_of_brand = sorted(df.loc[df["brand"] == brand, "model"].unique())
model_name = col2.selectbox("Model", models_of_brand)

# Defaults taken from similar cars in the data
similar = df[(df["brand"] == brand) & (df["model"] == model_name)]

# ---- Usage
st.subheader("Usage")
col1, col2 = st.columns(2)
vehicle_age = col1.number_input("Car age (years)", min_value=0, max_value=30, value=5)
km_driven = col2.number_input("Kilometers driven", min_value=0, max_value=500_000,
                              value=50_000, step=1_000)

# ---- Specs
st.subheader("Specifications")
col1, col2 = st.columns(2)
fuel_options = sorted(df["fuel_type"].unique())
transmission_options = sorted(df["transmission_type"].unique())
seller_options = sorted(df["seller_type"].unique())

fuel_type = col1.selectbox("Fuel type", fuel_options,
                           index=fuel_options.index(similar["fuel_type"].mode()[0]))
transmission = col2.selectbox("Transmission", transmission_options,
                              index=transmission_options.index(similar["transmission_type"].mode()[0]))
seller_type = col1.selectbox("Seller type", seller_options)
seats = col2.number_input("Seats", min_value=2, max_value=9, value=int(similar["seats"].mode()[0]))
engine = col1.number_input("Engine (cc)", min_value=int(df["engine"].min()),
                           max_value=int(df["engine"].max()), value=int(similar["engine"].median()))
max_power = col2.number_input("Max power (bhp)", min_value=float(df["max_power"].min()),
                              max_value=float(df["max_power"].max()),
                              value=float(similar["max_power"].median()))
mileage = col1.number_input("Mileage (km/l)", min_value=float(df["mileage"].min()),
                            max_value=float(df["mileage"].max()),
                            value=float(similar["mileage"].median()))

st.caption("Engine, power, mileage and seats are pre-filled from similar cars in the data. Change them if yours differ.")

# ---- Prediction
if st.button("Predict price", type="primary"):
    car = {
        "brand": brand,
        "model": model_name,
        "vehicle_age": vehicle_age,
        "km_driven": km_driven,
        "seller_type": seller_type,
        "fuel_type": fuel_type,
        "transmission_type": transmission,
        "mileage": mileage,
        "engine": engine,
        "max_power": max_power,
        "seats": seats,
    }
    price = inference(car)
    low, high = price * (1 - TYPICAL_ERROR), price * (1 + TYPICAL_ERROR)

    st.success("Prediction ready")
    st.metric("Estimated price", f"{price:,.0f} INR")
    st.write(f"Likely range: **{low:,.0f} – {high:,.0f} INR**")
st.caption(f"The range is the estimate ±{TYPICAL_ERROR:.0%}. On cars the model had never seen, about 8 in 10 real prices fell inside this range.")    
