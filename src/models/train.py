import pandas as pd
import joblib
from xgboost import XGBRegressor

# Charger les données 
X_train_scaled = pd.read_csv("/Users/fatihaidder/examen-dvc/data/processed/X_train_scaled.csv")
y_train = pd.read_csv("/Users/fatihaidder/examen-dvc/data/processed/y_train.csv").squeeze()
best_params = joblib.load("/Users/fatihaidder/examen-dvc/models/best_params.pkl")

# Entraîner le modèle XGBoost
model = XGBRegressor(random_state=42, objective='reg:squarederror', **best_params)
model.fit(X_train_scaled, y_train)

# Sauvegarder le modèle entraîné
joblib.dump(model, "/Users/fatihaidder/examen-dvc/models/model.pkl")

print("Modèle XGBoost entraîné et sauvegardé dans models/model.pkl")
