# 💳 Credit Card Fraud Detection

A machine learning project to detect fraudulent credit card transactions using the [Kaggle Credit Card Fraud Detection dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud). Three classification models are compared — Logistic Regression, Random Forest, and XGBoost — with SMOTE applied to handle class imbalance.

---

## 📊 Dataset

- **Source**: [Kaggle - Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
- **Size**: 284,807 transactions
- **Fraud cases**: 492 (0.17%) — highly imbalanced
- **Features**: 30 (Time, V1–V28 via PCA, Amount) + Class label

> ⚠️ The dataset (`creditcard.csv`) is not included in this repo due to its size (~143MB). Download it from Kaggle and place it in the project root.

---

## 🔧 Project Workflow

1. **Data Loading & Exploration** — shape, class distribution, correlation heatmap
2. **Data Cleaning** — null check, duplicate removal
3. **Feature Preprocessing** — StandardScaler on `Amount` and `Time`
4. **Train-Test Split & SMOTE** — 80/20 split, SMOTE to balance training data
5. **Model Training** — Logistic Regression, Random Forest, XGBoost
6. **Model Evaluation** — Classification report, ROC-AUC, ROC Curve comparison
7. **Hyperparameter Tuning** — RandomizedSearchCV on XGBoost
8. **Confusion Matrices** — Visual comparison across all models
9. **Feature Importance** — Top 15 features from tuned XGBoost
10. **Model Saving** — Best model saved as `fraud_detection_model.pkl`

---

## 📈 Results

| Model | Fraud Precision | Fraud Recall | ROC-AUC |
|---|---|---|---|
| Logistic Regression | 0.05 | 0.87 | ~0.95 |
| Random Forest | 0.91 | 0.75 | ~0.98 |
| XGBoost (Tuned) | 0.74 | 0.78 | ~0.97 |

> **Best model**: Random Forest — highest precision on fraud class, minimizing false alarms.

---

## 🚀 How to Run

### 1. Clone the repo
```bash
git clone https://github.com/your-username/credit-card-fraud-detection.git
cd credit-card-fraud-detection
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Download the dataset
Download `creditcard.csv` from [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) and place it in the project root.

### 4. Run the notebook
```bash
jupyter notebook credit_card.ipynb
```

---

## 📁 Project Structure

```
credit-card-fraud-detection/
│
├── credit_card.ipynb           # Main notebook
├── fraud_detection_model.pkl   # Saved XGBoost model (generated after run)
├── requirements.txt            # Dependencies
├── .gitignore
└── README.md
```

---

## 🛠️ Tech Stack

- Python 3.x
- pandas, numpy
- matplotlib, seaborn
- scikit-learn
- imbalanced-learn (SMOTE)
- XGBoost
- joblib

---

## 📝 Notes

- Logistic Regression shows very low precision (0.05) on fraud despite high recall — this is expected behavior when SMOTE-trained models predict on imbalanced real-world data. It catches most frauds but generates many false positives.
- Random Forest strikes the best balance for a production use case where false positives (blocking legit transactions) have real business cost.
