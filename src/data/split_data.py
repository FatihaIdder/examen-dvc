import pandas as pd
from sklearn.model_selection import train_test_split

# Charger les données
data = pd.read_csv("data/raw/raw.csv")

# Afficher les colonnes pour vérifier
print("Colonnes du dataset :", data.columns.tolist())

# Supprimer la colonne 'date' si elle existe
if 'date' in data.columns:
    data = data.drop(columns=['date'])
    print("Colonne 'date' supprimée.")

# Séparer features (X) et cible (y)
X = data.iloc[:, :-1]  # Toutes les colonnes sauf la dernière
y = data.iloc[:, -1]   # Dernière colonne : silica_concentrate

# Vérifier les types de données
print("\nTypes des colonnes de X :")
print(X.dtypes)

# Split en train/test (80/20)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Sauvegarder les fichiers
X_train.to_csv("data/processed/X_train.csv", index=False)
X_test.to_csv("data/processed/X_test.csv", index=False)
y_train.to_csv("data/processed/y_train.csv", index=False)
y_test.to_csv("data/processed/y_test.csv", index=False)

print("\nSplit terminé. Fichiers sauvegardés dans data/processed/")
