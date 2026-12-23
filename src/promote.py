import json
import math
import yaml
import mlflow
import mlflow.statsmodels

with open("params.yaml") as f:
    params = yaml.safe_load(f)

mlflow.set_tracking_uri("http://127.0.0.1:5000")

client = mlflow.MlflowClient()

name = "IPC-Maroc"

candidate = client.get_model_version_by_alias(
    name,
    "candidate"
)

run = client.get_run(candidate.run_id)
metrics = run.data.metrics

mae = metrics["test_mae"]
baseline_mae = metrics["baseline_test_mae"]

max_mae = params["quality"]["max_mae"]

print("MAE ARIMA :", mae)
print("MAE baseline :", baseline_mae)

# Contrôle qualité
if not math.isfinite(mae) or mae > max_mae or mae >= baseline_mae:
    print("Contrôle qualité échoué")
    raise SystemExit(1)

# Récupérer le modèle validé depuis le registre
model = mlflow.statsmodels.load_model(
    f"models:/{name}/{candidate.version}"
)

model.save("models/arima.pkl")

# Promotion
client.set_registered_model_alias(
    name,
    "production",
    candidate.version
)

client.set_model_version_tag(
    name,
    candidate.version,
    "quality_check",
    "PASSED"
)

# Métadonnées pour notre future API
info = {
    "model": name,
    "algorithm": "ARIMA(1,1,0)",
    "version": candidate.version,
    "metrics": metrics
}

with open("models/model_info.json", "w") as f:
    json.dump(info, f, indent=4)

print("Contrôle qualité réussi")
print("Modèle promu en production")