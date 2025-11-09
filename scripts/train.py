import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import joblib
import os

# === CAMINHO CORRETO (RAIZ DO PROJETO) ===
SCRIPT_DIR = os.path.dirname(__file__)
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
REPORTS_DIR = os.path.join(PROJECT_ROOT, 'reports')
DATA_DIR = os.path.join(PROJECT_ROOT, 'data', 'processed')

print(f"Projeto: {PROJECT_ROOT}")
print(f"Relatórios: {REPORTS_DIR}")

os.makedirs(REPORTS_DIR, exist_ok=True)
test_file = os.path.join(REPORTS_DIR, 'test.txt')
with open(test_file, 'w') as f:
    f.write('ok')
os.remove(test_file)
print("   Pasta OK")

# Carregar dados
print("\nCarregando dados...")
X_train = np.load(os.path.join(DATA_DIR, 'X_train.npy'))
X_test = np.load(os.path.join(DATA_DIR, 'X_test.npy'))
y_train = np.load(os.path.join(DATA_DIR, 'y_train.npy'))
y_test = np.load(os.path.join(DATA_DIR, 'y_test.npy'))
feature_names = pd.read_csv(os.path.join(DATA_DIR, 'feature_names.csv'), header=None)[0].tolist()

print(f"X_train: {X_train.shape}, X_test: {X_test.shape}")

# Modelos
models = {
    'Random Forest': RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42),
    'SVM': SVC(kernel='rbf', C=1.0, gamma='scale', random_state=42),
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42)
}

results = {}
plt.figure(figsize=(15, 5))

for i, (name, model) in enumerate(models.items(), 1):
    print(f"\nTreinando {name}...")
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    
    results[name] = {'Accuracy': acc, 'Precision': prec, 'Recall': rec, 'F1': f1}
    
    cm = confusion_matrix(y_test, y_pred)
    plt.subplot(1, 3, i)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False)
    plt.title(f'{name}\nAcc: {acc:.3f}')
    plt.ylabel('True')
    plt.xlabel('Predicted')

plt.tight_layout()
plt.savefig(os.path.join(REPORTS_DIR, 'confusion_matrices.png'), dpi=300, bbox_inches='tight')
print(f"Matriz salva: {os.path.join(REPORTS_DIR, 'confusion_matrices.png')}")
plt.show()

# Tabela
results_df = pd.DataFrame(results).T.round(4)
print("\n" + "="*60)
print("RESULTADOS FINAIS".center(60))
print("="*60)
print(results_df)
print("="*60)

csv_path = os.path.join(REPORTS_DIR, 'results_comparison.csv')
results_df.to_csv(csv_path)
print(f"Tabela salva: {csv_path}")

# Feature Importance
print("\nGerando Feature Importance...")
rf = models['Random Forest']
importances = rf.feature_importances_
indices = np.argsort(importances)[::-1][:15]

plt.figure(figsize=(12, 6))
plt.title("Top 15 Features (Random Forest)")
plt.bar(range(len(indices)), importances[indices])
plt.xticks(range(len(indices)), [feature_names[i] for i in indices], rotation=45, ha='right')
plt.ylabel('Importância')
plt.tight_layout()
plt.savefig(os.path.join(REPORTS_DIR, 'feature_importance.png'), dpi=300, bbox_inches='tight')
print(f"Gráfico salvo: {os.path.join(REPORTS_DIR, 'feature_importance.png')}")
plt.show()

print("\nPROJETO 100% CONCLUÍDO!")