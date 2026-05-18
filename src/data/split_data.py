import pandas as pd
from sklearn.model_selection import train_test_split

# Charger les données
data = pd.read_csv("/Users/fatihaidder/examen-dvc/data/raw/raw.csv")

# Créer des features dérivées (3-4 max pour gagner du temps)
data['starch_to_amina_ratio'] = data['starch_flow'] / data['amina_flow']
data['iron_to_ore_ratio'] = data['iron_feed'] / data['ore_pulp_flow']
data['air_flow_times_level'] = data['ave_flot_air_flow'] * data['ave_flot_level']

# Exclure 'date' et la cible
X = data.drop(columns=['date', 'silica_concentrate'])
y = data['silica_concentrate']

# Split en train/test (80/20)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Sauvegarder les datasets
X_train.to_csv("/Users/fatihaidder/examen-dvc/data/processed/X_train.csv", index=False)
X_test.to_csv("/Users/fatihaidder/examen-dvc/data/processed/X_test.csv", index=False)
y_train.to_csv("/Users/fatihaidder/examen-dvc/data/processed/y_train.csv", index=False, header=["silica_concentrate"])
y_test.to_csv("/Users/fatihaidder/examen-dvc/data/processed/y_test.csv", index=False, header=["silica_concentrate"])

print("Split terminé avec features dérivées.")
