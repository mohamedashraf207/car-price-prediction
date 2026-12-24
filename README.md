# 🚗 Car Price Prediction

A machine learning project that estimates the market price of a used car from its brand, model, age, mileage, fuel type, transmission and engine specifications. It includes the full experiment notebook and an interactive Streamlit app.

## Demo
🔗 **Live app:** <[car-price-predictor-788.streamlit.app](https://car-price-predictor-788.streamlit.app/)>

## Features
- Predicts the price in INR from 11 car attributes
- Shows a likely price range (the estimate ±10%, the model's typical error on unseen cars)
- Dropdowns for brand and model, with the specifications pre-filled from similar cars in the data

## Dataset
The CarDekho used-car dataset (Indian market), from [Kaggle](https://www.kaggle.com/datasets/manishkr1754/cardekho-used-car-data).
- 15,411 listings, 14 columns
- Features: brand, model, vehicle age, kilometers driven, seller type, fuel type, transmission, mileage (km/l), engine size, max power, seats
- Target: `selling_price` (INR)
- The file is included in this repository at `data/cardekho_dataset.csv`

## Approach
1. **Exploration:** distributions, correlations, price by category, outlier checks
2. **Preprocessing:** removed 14 invalid rows (12 with `km_driven` > 500,000 and 2 with 0 seats), grouped rare models (fewer than 20 listings) as "Other", one-hot encoded categories, scaled numeric features (everything fitted on the training set only)
3. **Models:** Linear Regression (baseline), Random Forest and XGBoost, compared on a validation split carved out of the training data. XGBoost was tuned over 12 settings
4. **Target:** the models are trained on log(price) because the raw price is heavily skewed, and predictions are converted back to INR
5. **Evaluation:** the final model is scored once on a held-out test set that was never used for any choice
6. **Export:** the model, scaler and column information are saved together in `model/model.pkl`

## Results
Final model: tuned XGBoost, evaluated on a held-out test set of 3,080 cars.

| Metric | Value |
|---|---|
| R² | 0.941 |
| MAE | ≈ 89,100 INR |
| RMSE | ≈ 194,800 INR |
| Median error | ≈ 9.6 % |

| Model | R² | MAE (INR) |
|---|---|---|
| XGBoost (tuned) | 0.941 | ≈ 89,100 |
| Random Forest | 0.930 | ≈ 96,200 |
| XGBoost (default) | 0.919 | ≈ 93,400 |
| Linear Regression | 0.910 | ≈ 108,700 |

## Run locally
Requires Python 3.14.

```bash
git clone <your repository URL>
cd <repository folder name>
pip install -r requirements.txt
streamlit run app.py
```

The app opens at http://localhost:8501.

To explore the experiments, open the notebook:
```bash
jupyter notebook car_price_prediction.ipynb
```

## Project structure
```
├── app.py                       # Streamlit app
├── car_price_prediction.ipynb   # EDA, preprocessing, training, evaluation, export
├── model/
│   ├── __init__.py
│   ├── predict.py               # loads the model and runs inference
│   ├── preprocess.py            # prepares new input for the model
│   └── model.pkl                # saved model, scaler and column information
├── data/
│   └── cardekho_dataset.csv
├── requirements.txt
├── CONTRIBUTIONS.md
└── README.md
```

## Limitations
- Trained on Indian listings, so predictions are only valid for that market (prices in INR).
- Rare models (fewer than 20 listings) are treated as "Other", so their estimates rely mostly on brand and specifications.
- Prices of very expensive luxury cars have a larger absolute error.
- The saved model depends on the library versions in `requirements.txt`; use them to avoid loading problems.

## Author
Mohamed. See [CONTRIBUTIONS.md](CONTRIBUTIONS.md).
