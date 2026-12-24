from pathlib import Path

import joblib
import pandas as pd

from .preprocess import prepare_input

MODEL_PATH = Path(__file__).parent / "model.pkl"
_bundle = None


def load_bundle():
    global _bundle
    if _bundle is None:
        _bundle = joblib.load(MODEL_PATH)
    return _bundle


def inference(data):
    """Predict the price (INR) of one car, given a dict of its features.

    Required keys: brand, model, vehicle_age, km_driven, seller_type,
    fuel_type, transmission_type, mileage, engine, max_power, seats.
    """
    bundle = load_bundle()
    raw = pd.DataFrame([data])
    features = prepare_input(raw, bundle)
    return float(bundle["model"].predict(features)[0])