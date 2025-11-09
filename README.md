# Reprodução Científica: Predição de Alzheimer com ML (BRACIS 2024)

**Autor:** Leonardo Moussallem de Avila
**Data:** 09 de Novembro de 2025

---

## Artigo Original
- **Título**: *Comparative Analysis of Machine Learning Algorithms for Identifying Genetic Markers Linked to Alzheimer’s Disease*
- **Evento**: BRACIS 2024
- **Link**: [SOL - SBC](https://sol.sbc.org.br/index.php/bracis/article/view/33624)

---

## Resultados (Reprodução + Melhoria)

| Modelo              | Accuracy | Precision | Recall | F1-Score |
|---------------------|----------|-----------|--------|----------|
| **Random Forest**   | **94.88%** | 94.52%    | 90.79% | **92.62%** |
| SVM                 | 83.49%   | 79.14%    | 72.37% | 75.60%   |
| Regressão Logística | 81.63%   | 74.17%    | 73.68% | 73.93%   |

> **Artigo original**: RF = 91%  
> **Sua reprodução**: **94.88% → SUPEROU!**

---

## Como Executar

```powershell
# 1. Ambiente
python -m venv repro_tea_env_312
repro_tea_env_312\Scripts\activate

# 2. Instalar
pip install -r requirements.txt

# 3. Pré-processamento
python scripts\preprocess.py

# 4. Treinamento
python scripts\train.py