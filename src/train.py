import pandas as pd
import numpy as np
import yaml
import mlflow

from pathlib import Path
from sklearn.base import clone
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    mean_absolute_percentage_error
)

# Configuration
with open("params.yaml") as f:
    params = yaml.safe_load(f)

# Chargement des données
df = pd.read_csv("data/processed/ipc_features.csv")

X = df.drop(columns=["date", "ipc"])
y = df["ipc"]

split = int(len(df) * params["training"]["train_ratio"])

X_train = X.iloc[:split]
y_train = y.iloc[:split]

# Validation chronologique
cv = TimeSeriesSplit(
    n_splits=params["training"]["cv_splits"]
)

# Configuration MLflow
mlflow.set_tracking_uri("http://127.0.0.1:5000")
mlflow.set_experiment("IPC-Maroc")

models = {
    "Baseline": None,

    "LinearRegression": LinearRegression(),

    "RandomForest": RandomForestRegressor(
        n_estimators=params["random_forest"]["n_estimators"],
        max_depth=params["random_forest"]["max_depth"],
        random_state=params["training"]["random_state"]
    )
}

results = []

for name, model in models.items():

    with mlflow.start_run(run_name=name):

        errors = []

        for train_idx, val_idx in cv.split(X_train):

            X_tr = X_train.iloc[train_idx]
            X_val = X_train.iloc[val_idx]

            y_tr = y_train.iloc[train_idx]
            y_val = y_train.iloc[val_idx]

            if model is None:
                predictions = X_val["lag_1"]
            else:
                fitted = clone(model)
                fitted.fit(X_tr, y_tr)
                predictions = fitted.predict(X_val)

            errors.append({
                "mae": mean_absolute_error(
                    y_val, predictions
                ),
                "rmse": np.sqrt(mean_squared_error(
                    y_val, predictions
                )),
                "mape": mean_absolute_percentage_error(
                    y_val, predictions
                ) * 100
            })

        metrics = pd.DataFrame(errors).mean().to_dict()

        mlflow.log_param("model", name)
        mlflow.log_param("cv_splits", cv.n_splits)

        if model is not None:
            mlflow.log_params(model.get_params())

        mlflow.log_metrics(metrics)

        results.append({
            "model": name,
            **metrics
        })

        print(name, metrics)

results = pd.DataFrame(results).sort_values("mae")

Path("reports").mkdir(exist_ok=True)

results.to_csv(
    "reports/validation_results.csv",
    index=False
)

print("\nComparaison des modèles :")
print(results.to_string(index=False)) 
