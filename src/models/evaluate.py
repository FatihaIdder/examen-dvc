import pandas as pd
import pickle
import json
from sklearn.metrics import mean_squared_error, r2_score

# Charger les données et le modèle
X_test_scaled = pd.read_csv("data/processed/X_test_scaled.csv")
y_test = pd.read_csv("data/processed/y_test.csv").values.ravel()

with open("models/model.pkl", "rb") as f:
    model = pickle.load(f)

# Prédictions
y_pred = model.predict(X_test_scaled)

# Métriques
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
metrics = {"mse": float(mse), "r2": float(r2)}

# Sauvegarder les métriques
with open("metrics/scores.json", "w") as f:
    json.dump(metrics, f)

# Sauvegarder les prédictions
results = pd.DataFrame({
    "y_true": y_test,
    "y_pred": y_pred,
})
results.to_csv("data/processed/predictions.csv", index=False)

print(f"Évaluation terminée. MSE: {mse:.4f}, R2: {r2:.4f}")
print("Fichiers sauvegardés dans metrics/scores.json et data/processed/predictions.csv")
