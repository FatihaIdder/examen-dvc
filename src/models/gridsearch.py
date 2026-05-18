import pandas as pd
import joblib
from xgboost import XGBRegressor
from sklearn.model_selection import GridSearchCV

# Charger les données SCALÉES (conforme à l'examen)
X_train_scaled = pd.read_csv("/Users/fatihaidder/examen-dvc/data/processed/X_train_scaled.csv")
y_train = pd.read_csv("/Users/fatihaidder/examen-dvc/data/processed/y_train.csv").squeeze()

# Définir le modèle XGBoost et la grille de paramètres
model = XGBRegressor(random_state=42, objective='reg:squarederror')
param_grid = {
    "n_estimators": [200, 300],
    "max_depth": [3, 6, 9],
    "learning_rate": [0.01, 0.1],
    "subsample": [0.8, 1.0],
    "colsample_bytree": [0.8, 1.0],
}

# GridSearch (3 folds pour gagner du temps)
grid_search = GridSearchCV(
    estimator=model,
    param_grid=param_grid,
    cv=3,  # Réduit à 3 pour aller plus vite
    scoring="neg_mean_squared_error",
    n_jobs=-1,
)
grid_search.fit(X_train_scaled, y_train)

# Sauvegarder les meilleurs paramètres
best_params = grid_search.best_params_
joblib.dump(best_params, "/Users/fatihaidder/examen-dvc/models/best_params.pkl")

print(f"Meilleurs paramètres XGBoost : {best_params}")
print("GridSearch terminé. Fichier sauvegardé dans models/best_params.pkl")


