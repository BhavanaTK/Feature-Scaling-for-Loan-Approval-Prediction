# Feature-Scaling-for-Loan-Approval-Prediction
# Feature Scaling for Loan Approval Prediction

An end-to-end data preprocessing pipeline built in Python using Scikit-learn,
demonstrating industry best practices for preparing structured data before
training machine learning models.

---

## Overview

Raw data is rarely model-ready. This project systematically addresses every
preprocessing stage — from missing value checks and categorical encoding to
feature scaling and train-test splitting — on a real-world loan approval dataset.

**Dataset:** 4,269 loan application records | 13 features | Binary target (Approved / Rejected)

---

## Pipeline Stages

| Stage               | Method                          | Purpose                                      |
|---------------------|---------------------------------|----------------------------------------------|
| EDA                 | Histograms, Boxplots, Heatmap   | Understand distributions and correlations    |
| Encoding            | LabelEncoder                    | Convert categorical features to numeric      |
| Train-Test Split    | Stratified 80/20                | Preserve class balance across splits         |
| Scaling (Method 1)  | StandardScaler                  | Mean = 0, Std = 1                            |
| Scaling (Method 2)  | MinMaxScaler                    | Compress all values to [0, 1]                |
| Validation          | Distribution plots post-scaling | Confirm scaling applied correctly            |

---

## Dataset Features

| Feature                    | Type        |
|----------------------------|-------------|
| income_annum               | Numerical   |
| loan_amount                | Numerical   |
| loan_term                  | Numerical   |
| cibil_score                | Numerical   |
| residential_assets_value   | Numerical   |
| commercial_assets_value    | Numerical   |
| luxury_assets_value        | Numerical   |
| bank_asset_value           | Numerical   |
| no_of_dependents           | Numerical   |
| education                  | Categorical |
| self_employed              | Categorical |
| loan_status                | Target      |

---

## Tech Stack

- Python 3.x
- Pandas & NumPy — data manipulation
- Scikit-learn — preprocessing utilities
- Matplotlib & Seaborn — visualization

---

## Getting Started
```bash
git clone https://github.com/yourusername/loan-feature-scaling.git
cd loan-feature-scaling
pip install pandas numpy scikit-learn matplotlib seaborn
jupyter notebook Feature_Scaling_for_Loan_Approval_Prediction.ipynb
```

---

## Key Concepts

**Why Feature Scaling?**
Distance-based algorithms such as SVM, KNN, and Logistic Regression are
sensitive to the magnitude of input features. Without scaling, features with
large ranges (e.g., income in millions) disproportionately influence model
predictions over features with smaller ranges (e.g., loan term in years).

**StandardScaler vs MinMaxScaler**
- StandardScaler: Preferred for normally distributed data; more robust to outliers
- MinMaxScaler: Preferred when a strictly bounded [0, 1] range is required;
  sensitive to extreme outlier values

**Preventing Data Leakage**
The scaler is fitted exclusively on training data using .fit_transform(),
then applied to the test set using .transform() only. This ensures that
test set statistics never influence the preprocessing parameters.

---

## Author

[Your Name]
LinkedIn: https://www.linkedin.com/in/bhavanatk/
GitHub: https://github.com/BhavanaTK
