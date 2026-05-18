import pandas as pd
import joblib
import json
from sklearn.metrics import mean_squared_error, r2_score

# Charger les données de test SCALÉES et le modèle
X_test_scaled = pd.read_csv("/Users/fatihaidder/examen-dvc/data/processed/X_test_scaled.csv")
y_test = pd.read_csv("/Users/fatihaidder/examen-dvc/data/processed/y_test.csv").squeeze()
model = joblib.load("/Users/fatihaidder/examen-dvc/models/model.pkl")

# Prédire
y_pred = model.predict(X_test_scaled)

# Métriques
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

# Sauvegarder les métriques dans metrics/scores.json
metrics = {"mse": mse, "r2": r2}
with open("/Users/fatihaidder/examen-dvc/metrics/scores.json", "w") as f:
    json.dump(metrics, f)

print(f"MSE (XGBoost) : {mse:.4f}")
print(f"R² Score (XGBoost) : {r2:.4f}")
print("Métriques sauvegardées dans metrics/scores.json")
