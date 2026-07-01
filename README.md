# Telco Customer Churn Prediction

Machine learning pipeline to predict customer churn for a telecom company using the IBM Telco Customer Churn dataset. The project covers data cleaning, feature engineering, model comparison, and interpretability analysis.

## Overview

Customer churn is one of the most costly problems for subscription-based businesses. This project builds a classification pipeline to identify customers likely to churn, so a business can prioritize retention efforts.

## Dataset

- **Source:** [IBM Telco Customer Churn dataset](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) (Kaggle)
- **Size:** 7,043 customers, 21 original features → 7,032 rows after cleaning
- **Target:** `Churn` (Yes/No) — ~26.6% churn rate (imbalanced classification)

## Approach

1. **Data Cleaning**
   - Converted `TotalCharges` to numeric, handled missing values
   - Dropped non-predictive `customerID` column

2. **Feature Engineering**
   - `ChargesPerTenure` — total charges normalized by tenure
   - `ServiceCount` — count of subscribed add-on services (online security, backup, tech support, streaming, etc.)
   - `longTermCustomer` — flag for customers with tenure > 12 months
   - One-hot encoded categorical variables → 34 final features

3. **Exploratory Data Analysis**
   - Churn distribution by contract type, internet service, monthly charges, and tenure

4. **Modeling**
   - Logistic Regression, Random Forest, and XGBoost classifiers
   - Applied class-weight balancing to handle churn imbalance
   - Standardized features with `StandardScaler`

5. **Interpretability**
   - Used SHAP to explain model predictions and identify key churn drivers

## Results

| Model | Accuracy | AUC | Recall (Churn) |
|---|---|---|---|
| Logistic Regression (balanced) | 73.6% | **0.83** | **79%** |
| Random Forest (balanced) | 78.9% | 0.82 | 47% |
| XGBoost | 75.9% | 0.81 | 47% |

The balanced Logistic Regression model was chosen as the best fit for this problem — it catches the most at-risk customers (79% recall), which matters more than raw accuracy when the cost of missing a churner outweighs the cost of a false alarm.

## Tech Stack

Python, Pandas, Scikit-learn, XGBoost, SHAP, Seaborn, Matplotlib

## How to Run

```bash
pip install -r requirements.txt
jupyter notebook telco_customer.ipynb
```

## Repository Structure

```
├── telco_customer.ipynb          # Main analysis notebook
├── WA_Fn-UseC_-Telco-Customer-Churn.csv   # Dataset
├── requirements.txt              # Dependencies
└── README.md
```
