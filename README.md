# PropValue: House Price Prediction for Pune

PropValue is a web app that estimates the price of a residential property in Pune using machine learning.

**Live app:** https://propvalue-pune.streamlit.app

## Features

- **Price Prediction:** estimated price, price per sq. ft. and similar properties from the dataset
- **Market Analysis:** most expensive and most affordable localities, price by BHK, and area vs price
- **About Project:** objective, technologies and team

## Technologies

Python, Pandas, NumPy, Scikit-learn, Streamlit

## Data preparation

- Removed duplicate rows
- Converted area ranges (such as 1000 - 1400) to their average
- Removed homes with under 300 sq. ft. per bedroom
- Removed the lowest and highest 2% by price per sq. ft.

## Model results

Tested on 20% of the filtered data. Errors are in ₹ lakh.

| Model | R² | MAE | RMSE |
|---|---|---|---|
| **Linear Regression (selected)** | **0.681** | 29.31 | 51.15 |
| Random Forest | 0.633 | 27.98 | 54.90 |
| Decision Tree | 0.365 | 33.03 | 72.15 |

Linear Regression was selected because it had the highest R². Random Forest had a slightly lower average error (MAE).

## Limitations

Predictions are rough estimates. The model does not consider factors such as building age or amenities.

## Run locally

```
pip install -r requirements.txt
streamlit run app.py
```

To retrain the model:

```
python train_model.py
```

## Team

- Kritika Khandelwal
- Lavanya Patil
- Madhavi Nikam
- Shardul Mahamuni
