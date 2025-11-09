# scripts/preprocess.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib
import os

# === CAMINHO ABSOLUTO (RAIZ DO PROJETO) ===
SCRIPT_DIR = os.path.dirname(__file__)           # C:\...\reproducao_tea\scripts
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)       # C:\...\reproducao_tea
DATA_PATH = os.path.join(PROJECT_ROOT, 'data', 'alzheimers_snps.csv')
OUTPUT_DIR = os.path.join(PROJECT_ROOT, 'data', 'processed')

print(f"Projeto: {PROJECT_ROOT}")
print(f"CSV: {DATA_PATH}")

if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(f"CSV não encontrado: {DATA_PATH}")

# Criar pasta de saída
os.makedirs(OUTPUT_DIR, exist_ok=True)
print(f"Pasta criada: {OUTPUT_DIR}")

# Carregar
print("\nCarregando dados...")
data = pd.read_csv(DATA_PATH)
print(f"Amostras: {len(data)} | Features: {len(data.columns)}")

# Label
label_col = 'Diagnosis'
labels = data[label_col].astype(int)

# Features
drop_cols = ['PatientID', 'DoctorInCharge', label_col]
features = data.drop(columns=[c for c in drop_cols if c in data.columns])

print(f"Features após drop: {features.shape[1]}")

# Tratar NaNs
features = features.fillna(features.median(numeric_only=True))

# Normalizar
scaler = StandardScaler()
features_scaled = scaler.fit_transform(features)

# Dividir
X_train, X_test, y_train, y_test = train_test_split(
    features_scaled, labels, test_size=0.2, random_state=42, stratify=labels
)

# Salvar
np.save(os.path.join(OUTPUT_DIR, 'X_train.npy'), X_train)
np.save(os.path.join(OUTPUT_DIR, 'X_test.npy'), X_test)
np.save(os.path.join(OUTPUT_DIR, 'y_train.npy'), y_train)
np.save(os.path.join(OUTPUT_DIR, 'y_test.npy'), y_test)
joblib.dump(scaler, os.path.join(OUTPUT_DIR, 'scaler.pkl'))

pd.DataFrame({'feature': features.columns}).to_csv(
    os.path.join(OUTPUT_DIR, 'feature_names.csv'), index=False, header=False
)

print(f"\nPRÉ-PROCESSAMENTO CONCLUÍDO!")
print(f"X_train: {X_train.shape}, X_test: {X_test.shape}")
print(f"Arquivos salvos em: {OUTPUT_DIR}")