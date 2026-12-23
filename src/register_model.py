import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import yaml
import mlflow
import mlflow.statsmodels

from pathlib import Path
from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    mean_absolute_percentage_error
)

with open("params.yaml") as f:
    params = yaml.safe_load(f)

df = pd.read_csv(
    "data/processed/ipc_features.csv",
    parse_dates=["date"]
)

split = int(len(df) * params["training"]["train_ratio"])

train = df.iloc[:split]
test = df.iloc[split:]

order = tuple(params["arima"]["order"])

# Evaluation sur les données de test
model = ARIMA(
    train["ipc"].to_numpy(),
    order=order
).fit()

predictions = []

for actual in test["ipc"]:

    prediction = model.forecast(steps=1)[0]
    predictions.append(prediction)

    model = model.append([actual], refit=False)

metrics = {
    "test_mae": mean_absolute_error(test["ipc"], predictions),
    "test_rmse": np.sqrt(
        mean_squared_error(test["ipc"], predictions)
    ),
    "test_mape": mean_absolute_percentage_error(
        test["ipc"], predictions
    ) * 100,
    "baseline_test_mae": mean_absolute_error(
        test["ipc"], test["lag_1"]
    )
}

print("Métriques finales :", metrics)

# Sauvegarder les prédictions
results = pd.DataFrame({
    "date": test["date"],
    "actual": test["ipc"],
    "predicted": predictions
})

Path("reports").mkdir(exist_ok=True)
Path("models").mkdir(exist_ok=True)

results.to_csv("reports/test_predictions.csv", index=False)

pd.DataFrame([metrics]).to_csv(
    "reports/test_metrics.csv", index=False
)

# Graphique
plt.figure(figsize=(12, 5))
plt.plot(test["date"], test["ipc"], label="IPC réel")
plt.plot(test["date"], predictions, "--", label="IPC prédit")
plt.title("ARIMA - Prévisions sur les données de test")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("reports/arima_predictions.png")
plt.close()

# Réentraîner sur tout l'historique disponible
final_model = ARIMA(
    df["ipc"].to_numpy(),
    order=order
).fit()



# Enregistrement MLflow
mlflow.set_tracking_uri("http://127.0.0.1:5000")
mlflow.set_experiment("IPC-Maroc")

with mlflow.start_run(run_name="ARIMA-Final"):

    mlflow.log_param("order", str(order))
    mlflow.log_param("evaluation_train_size", len(train))
    mlflow.log_param("evaluation_test_size", len(test))
    mlflow.log_param("final_train_size", len(df))

    mlflow.log_metrics(metrics)
    mlflow.set_tag("evaluation", "backtest_before_full_refit")

    mlflow.log_artifact("reports/test_predictions.csv")
    mlflow.log_artifact("reports/test_metrics.csv")
    mlflow.log_artifact("reports/arima_predictions.png")

    model_info = mlflow.statsmodels.log_model(
        final_model,
        name="arima"
    )

    version = mlflow.register_model(
        model_info.model_uri,
        "IPC-Maroc"
    )

    client = mlflow.MlflowClient()

    client.set_registered_model_alias(
        "IPC-Maroc",
        "candidate",
        version.version
    )

print("Modèle enregistré avec succès")
print("Version :", version.version)