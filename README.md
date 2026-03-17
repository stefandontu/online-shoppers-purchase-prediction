# Online Shoppers Purchasing Intention — ML Classification

A supervised machine learning project that predicts whether an online shopping session will result in a purchase, using the [Online Shoppers Purchasing Intention Dataset](https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset) from the UCI Machine Learning Repository.

---

## 📌 Overview

This project was developed as part of an Artificial Intelligence course assignment. It covers the full ML pipeline:
- **Exploratory Data Analysis (EDA)** — class frequency plots, histograms, percentile distributions
- **Statistical Feature Selection** — Point-Biserial correlation (numeric features) and Pearson Chi-Squared tests (categorical features) to identify features significantly correlated with the target (`Revenue`)
- **Preprocessing** — Label encoding of categorical variables; optional MinMax, Standard, or Robust normalization
- **Classification** — Logistic Regression and Decision Tree classifiers evaluated across multiple train/test splits
- **Evaluation** — Accuracy, Recall, and F1-Score metrics

---

## 📂 Project Structure

```
.
├── main.py               # CLI entry point
├── eda.py                # Exploratory Data Analysis visualizations
├── feature_selection.py  # Point-Biserial & Chi-Squared feature selection
├── preprocessing.py      # Label encoding and feature scaling
├── models.py             # Model training and evaluation
├── dataset.csv           # Online Shoppers Purchasing Intention dataset
├── requirements.txt      # Python dependencies
└── README.md
```

---

## 🗃️ Dataset

The dataset contains **12,330 sessions** with **18 features**, including:

| Feature | Type | Description |
|---|---|---|
| `Administrative`, `Informational`, `ProductRelated` | Numeric | Number of pages visited per category |
| `*_Duration` | Numeric | Time spent on each page category |
| `BounceRates`, `ExitRates`, `PageValues` | Numeric | Google Analytics-style engagement metrics |
| `SpecialDay` | Numeric | Closeness to a special day (e.g. Valentine's Day) |
| `Month`, `VisitorType`, `Weekend` | Categorical | Session metadata |
| `OperatingSystems`, `Browser`, `Region`, `TrafficType` | Categorical | Technical/geographic metadata |
| `Revenue` | Boolean (target) | Whether the session ended in a purchase |

Source: [UCI ML Repository](https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset)

---

## ⚙️ Setup & Usage

### 1. Clone the repository
```bash
git clone https://github.com/<your-username>/online-shoppers-ml-classification.git
cd online-shoppers-ml-classification
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the script

```bash
# Default: Decision Tree on 10 splits, no scaling
python main.py

# Run both models with standard scaling across 5 splits
python main.py --model both --scaler standard --splits 5

# Exploratory Data Analysis only
python main.py --eda

# Feature selection tests only
python main.py --feature-selection --no-model

# Full pipeline: EDA + feature selection + both models + robust scaler
python main.py --eda --feature-selection --model both --scaler robust

# Logistic Regression with MinMax normalization
python main.py --model logistic --scaler minmax

# Decision Tree with depth limit of 4, 3 splits
python main.py --model decision_tree --max-depth 4 --splits 3
```

### CLI Options

| Option | Values | Default | Description |
|---|---|---|---|
| `--model` | `logistic` / `decision_tree` / `both` | `decision_tree` | Classifier(s) to train |
| `--scaler` | `none` / `minmax` / `standard` / `robust` | `none` | Feature scaling method |
| `--splits` | 1–10 | `10` | Number of random train/test splits |
| `--max-depth` | integer | `6` | Decision Tree max depth |
| `--eda` | flag | off | Run EDA visualizations |
| `--eda-split` | 1–10 | `1` | Split to use for class frequency plots |
| `--feature-selection` | flag | off | Run statistical feature selection |
| `--no-model` | flag | off | Skip model training |

---

## 🔬 Methods

### Exploratory Data Analysis (`eda.py`)
- **Class frequency plots** — distribution comparison across train/test splits for all categorical features and the target
- **Histograms** — overall distribution of each feature across the full dataset
- **Percentile distribution charts** — decile-wise breakdown of numerical features

### Feature Selection (`feature_selection.py`)
- **Point-Biserial correlation** — tests correlation between continuous features and the binary target; features with p ≤ 0.05 are flagged as significant
- **Pearson Chi-Squared test** — tests dependence between categorical features and `Revenue`; features with p ≤ 0.05 are flagged as significant

### Preprocessing (`preprocessing.py`)
- **Label Encoding** — encodes `Month`, `VisitorType`, and `Weekend` as integers
- **Scaling** (optional, via `--scaler`):
  - `minmax` — scales features to [0, 1]
  - `standard` — zero mean, unit variance
  - `robust` — robust to outliers

### Classification (`models.py`)
- **Logistic Regression** (`max_iter=1000`)
- **Decision Tree** (configurable `--max-depth`, default: 6)

Both models support evaluation across **1–10 independent 80/20 train/test splits** (random seeds 1–N).

---

## 📊 Results

Each model run prints per-split and average scores:

```
==================================================
  Model: Decision Tree (max_depth=6)
==================================================
  Split  1 | Accuracy: 0.8923  Recall: 0.6214  F1: 0.6891
  Split  2 | Accuracy: 0.8905  Recall: 0.6183  F1: 0.6844
  ...
  --------------------------------------------------
  Average   | Accuracy: 0.8898  Recall: 0.6201  F1: 0.6859
```

---

## 🛠️ Tech Stack

- **Python 3.x**
- `pandas` — data loading and manipulation
- `numpy` — numerical operations
- `scipy` — statistical tests (Point-Biserial, Chi-Squared)
- `scikit-learn` — preprocessing, model training, and evaluation
- `matplotlib` — data visualization
