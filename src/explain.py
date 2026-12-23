import pandas as pd
import numpy as np
import shap
import matplotlib.pyplot as plt

from statsmodels.tsa.arima.model import ARIMAResults

# Charger le modèle enregistré localement
model = ARIMAResults.load("models/arima.pkl")

assert model.model.order == (1, 1, 0)
assert model.model.trend == "n"

# Coefficient autorégressif
phi = float(model.arparams[0])

print("Coefficient AR :", phi)

df = pd.read_csv("data/processed/ipc_features.csv")

X = df[["lag_1", "lag_2"]]

split = int(len(df) * 0.8)

background = X.iloc[:split]

# Fonction de prédiction ARIMA(1,1,0)
def predict(data):

    data = np.asarray(data)

    lag_1 = data[:, 0]
    lag_2 = data[:, 1]

    return lag_1 + phi * (lag_1 - lag_2)


# Variables pour prédire le prochain mois
next_month = pd.DataFrame({
    "lag_1": [df["ipc"].iloc[-1]],
    "lag_2": [df["ipc"].iloc[-2]]
})

# Vérifier la cohérence avec Statsmodels
assert np.isclose(
    predict(next_month)[0],
    model.forecast(steps=1)[0]
)

# Explication SHAP
explainer = shap.Explainer(
    predict,
    background,
    algorithm="exact"
)

shap_values = explainer(X.tail(12))

# Importance globale
shap.plots.bar(shap_values, show=False)
plt.tight_layout()
plt.savefig("reports/shap_global.png", dpi=150)
plt.close()

# Explication locale du prochain mois
local = explainer(next_month)

shap.plots.waterfall(local[0], show=False)
plt.tight_layout()
plt.savefig("reports/shap_local.png", dpi=150)
plt.close()

print("Prévision du prochain mois :", predict(next_month)[0])
print("Graphiques SHAP générés avec succès")