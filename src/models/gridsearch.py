import pandas as pd
import pickle
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV

# Charger les données
X_train_scaled = pd.read_csv("data/processed/X_train_scaled.csv")
y_train = pd.read_csv("data/processed/y_train.csv").values.ravel()

# Définir le modèle et la grille de paramètres
model = RandomForestRegressor(random_state=42)
param_grid = {
    "n_estimators": [100, 200],
    "max_depth": [None, 10, 20],
    "min_samples_split": [2, 5],
    "min_samples_leaf": [1, 2],
}

# GridSearch
grid_search = GridSearchCV(
    estimator=model,
    param_grid=param_grid,
    cv=3,
    scoring="neg_mean_squared_error",
    n_jobs=-1,
    verbose=1,
)
grid_search.fit(X_train_scaled, y_train)

# Sauvegarder les meilleurs paramètres
best_params = grid_search.best_params_
with open("models/best_params.pkl", "wb") as f:
    pickle.dump(best_params, f)

print(f"Meilleurs paramètres : {best_params}")
