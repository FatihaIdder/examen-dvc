import pandas as pd
from sklearn.preprocessing import StandardScaler
import joblib

# Charger les données
X_train = pd.read_csv("/Users/fatihaidder/examen-dvc/data/processed/X_train.csv")
X_test = pd.read_csv("/Users/fatihaidder/examen-dvc/data/processed/X_test.csv")

# Initialiser le scaler
scaler = StandardScaler()

# Fit sur X_train et transformer X_train et X_test
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Sauvegarder les données scalées
pd.DataFrame(X_train_scaled, columns=X_train.columns).to_csv(
    "data/processed/X_train_scaled.csv", index=False
)
pd.DataFrame(X_test_scaled, columns=X_test.columns).to_csv(
    "data/processed/X_test_scaled.csv", index=False
)

# Sauvegarder le scaler (pour réutilisation)
joblib.dump(scaler, "models/scaler.pkl")

print("Normalisation terminée. Fichiers sauvegardés dans data/processed/ et models/")
