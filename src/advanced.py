import pandas as pd
import numpy as np
import yaml
import mlflow

from flaml import AutoML
from statsmodels.tsa.arima.model import ARIMA
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    mean_absolute_percentage_error
)

with open("params.yaml") as f:
    params = yaml.safe_load(f)

df = pd.read_csv("data/processed/ipc_features.csv")

X = df.drop(columns=["date", "ipc"])
y = df["ipc"]

split = int(len(df) * params["training"]["train_ratio"])

X_train = X.iloc[:split]
y_train = y.iloc[:split]

cv = TimeSeriesSplit(
    n_splits=params["training"]["cv_splits"]
)

mlflow.set_tracking_uri("http://127.0.0.1:5000")
mlflow.set_experiment("IPC-Maroc")

results = []

for name in ["ARIMA", "FLAML"]:

    with mlflow.start_run(run_name=name):

        errors = []

        for fold, (tr, val) in enumerate(
            cv.split(X_train), start=1
        ):

            X_tr = X_train.iloc[tr]
            X_val = X_train.iloc[val]

            y_tr = y_train.iloc[tr]
            y_val = y_train.iloc[val]

            if name == "ARIMA":

                order = tuple(params["arima"]["order"])

                model = ARIMA(
                    y_tr.to_numpy(),
                    order=order
                ).fit()

                predictions = []

                for actual in y_val:

                    prediction = model.forecast(steps=1)[0]
                    predictions.append(prediction)

                    model = model.append(
                        [actual], refit=False
                    )

            else:

                automl = AutoML()

                automl.fit(
                    X_train=X_tr,
                    y_train=y_tr,
                    task="regression",
                    metric="mae",
                    time_budget=params["automl"]["time_budget"],
                    estimator_list=["rf", "extra_tree", "lgbm"],
                    eval_method="cv",
                    split_type="time",
                    n_splits=params["automl"]["inner_cv_splits"],
                    n_jobs=2,
                    seed=42,
                    mlflow_logging=False,
                    verbose=0
                )

                predictions = automl.predict(X_val)

                mlflow.log_param(
                    f"fold_{fold}_estimator",
                    automl.best_estimator
                )

            errors.append({
                "mae": mean_absolute_error(y_val, predictions),
                "rmse": np.sqrt(
                    mean_squared_error(y_val, predictions)
                ),
                "mape": mean_absolute_percentage_error(
                    y_val, predictions
                ) * 100
            })

        metrics = pd.DataFrame(errors).mean().to_dict()

        mlflow.log_param("model", name)
        mlflow.log_metrics(metrics)

        results.append({"model": name, **metrics})

        print(name, metrics)

# Comparaison de tous les modèles
previous = pd.read_csv("reports/validation_results.csv")

final_results = pd.concat(
    [previous, pd.DataFrame(results)],
    ignore_index=True
).sort_values("mae")

final_results.to_csv(
    "reports/validation_all.csv",
    index=False
)

print("\nComparaison finale :")
print(final_results.to_string(index=False))