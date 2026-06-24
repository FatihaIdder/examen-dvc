import pandas as pd
import pickle
from sklearn.ensemble import RandomForestRegressor

# Charger les données et les meilleurs paramètres
X_train_scaled = pd.read_csv("data/processed/X_train_scaled.csv")
y_train = pd.read_csv("data/processed/y_train.csv").values.ravel()

with open("models/best_params.pkl", "rb") as f:
    best_params = pickle.load(f)

# Entraîner le modèle
model = RandomForestRegressor(**best_params, random_state=42)
model.fit(X_train_scaled, y_train)

# Sauvegarder le modèle
with open("models/model.pkl", "wb") as f:
    pickle.dump(model, f)

print("Modèle entraîné et sauvegardé dans models/model.pkl")
