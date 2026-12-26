import os
import pickle

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeRegressor

data = pd.read_csv("Pune_House_Cleaned.csv").drop_duplicates()


def to_sqft(value):
    """Convert '1200' or '1000 - 1400' to a number; anything else becomes NaN."""
    try:
        parts = [float(p) for p in str(value).split("-")]
        return sum(parts) / len(parts)
    except ValueError:
        return np.nan


data["total_sqft"] = data["total_sqft"].apply(to_sqft)
data["bhk"] = data["size"].str.extract(r"(\d+)", expand=False).astype(float)
data = data.dropna(subset=["price"])

data = data[data["total_sqft"] / data["bhk"] >= 300]
pps = data["price"] * 100000 / data["total_sqft"]
data = data[pps.between(pps.quantile(0.02), pps.quantile(0.98))]

numeric = ["total_sqft", "bath", "balcony", "bhk"]
categorical = ["area_type", "site_location"]

X = data[numeric + categorical]
y = data["price"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

preprocess = ColumnTransformer([
    ("num", SimpleImputer(strategy="median"), numeric),
    ("cat", Pipeline([
        ("fill", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ]), categorical),
])

models = {
    "Linear Regression": LinearRegression(),
    "Decision Tree": DecisionTreeRegressor(random_state=42),
    "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42),
}

best_name, best_model, best_r2 = None, None, -np.inf

for name, model in models.items():
    pipe = Pipeline([("preprocess", preprocess), ("model", model)])
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)

    r2 = r2_score(y_test, pred)
    mae = mean_absolute_error(y_test, pred)
    rmse = np.sqrt(mean_squared_error(y_test, pred))
    print(f"{name}: R2={r2:.3f}  MAE={mae:.2f}  RMSE={rmse:.2f}")

    if r2 > best_r2:
        best_name, best_model, best_r2 = name, pipe, r2

os.makedirs("model", exist_ok=True)
with open("model/house_price_model.pkl", "wb") as f:
    pickle.dump(best_model, f)

print(f"\nBest model: {best_name}. Saved to model/house_price_model.pkl")