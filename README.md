# CodeAlpha_CreditScoring

**CodeAlpha Machine Learning Internship – Task 1: Credit Scoring Model**

A machine learning project that predicts an individual's creditworthiness from past financial data using classification algorithms.

## Objective

Predict whether a person is **creditworthy** (likely to repay) or **risky**, based on financial history such as income, debt, credit utilization and payment history.

## Approach

1. **Data** – A synthetic financial dataset (5,000 records) is generated automatically. You can also use your own CSV (for example, a Kaggle credit dataset).
2. **Feature engineering** – New features derived from financial history:
   - `debt_to_income` = total debt / income
   - `loan_to_income` = loan amount / income
   - `late_per_line` = late payments / number of credit lines
3. **Models** – Logistic Regression, Decision Tree, Random Forest.
4. **Evaluation** – Precision, Recall, F1-Score and ROC-AUC on a held-out 20% test set (stratified split).

## Dataset Features

| Feature | Description |
|---|---|
| age | Age of the applicant |
| income | Annual income |
| employment_years | Years of employment |
| total_debt | Total outstanding debt |
| credit_utilization | Share of available credit in use (0–1) |
| late_payments | Number of late payments |
| num_credit_lines | Number of credit accounts |
| loan_amount | Requested loan amount |
| creditworthy | **Target** (1 = creditworthy, 0 = risky) |

## Results

| Model | Precision | Recall | F1-Score | ROC-AUC |
|---|---|---|---|---|
| Logistic Regression | 0.8874 | 0.8981 | 0.8927 | 0.9489 |
| Decision Tree | 0.8471 | 0.8135 | 0.8300 | 0.8733 |
| Random Forest | 0.8688 | 0.8808 | 0.8748 | 0.9334 |

Logistic Regression performed best on this dataset, with the highest ROC-AUC (about 0.95).

## Output Files

Running the script produces:
- `credit_scoring_results.csv` – model comparison table
- `credit_roc_curves.png` – ROC curves of all models
- `credit_feature_importance.png` – Random Forest feature importance

## How to Run

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run with the built-in synthetic dataset
python credit_scoring.py

# 3. Or run with your own CSV (numeric features + a 0/1 target column)
python credit_scoring.py --csv data.csv --target creditworthy
```

## Tech Stack

Python, Pandas, NumPy, Scikit-learn, Matplotlib

## Author

Your Name – CodeAlpha Machine Learning Intern
