# Machine Learning Pipeline on Noisy Data: UCI Bank Marketing Dataset

**Name:** Fiza Zahid
**Roll No:** 24F-AI-028
**Course:** Machine Learning
**Assignment:** 01
**Submitted to:** Sir Hamza Farooqi

---

## Project Overview

This project builds a complete machine learning pipeline on the [UCI Bank Marketing dataset](https://archive.ics.uci.edu/dataset/222/bank+marketing) to predict whether a client will subscribe to a term deposit (`y` = yes/no).

The data is noisy: missing values are hidden as the text `"unknown"`, some features contain outliers, and only about 12% of clients say "yes" (imbalanced classes). The goal is to handle this noisy data, compare multiple models, and improve accuracy with an ensemble method.

## Repository Contents

| File | Description |
|---|---|
| `bank_marketing_ml_pipeline.ipynb` | Jupyter Notebook with code, visualizations and comments explaining each step |
| `ML_Assignment01_Report_Fiza_Zahid.pdf` | Short 2-page report (preprocessing decisions, model comparison, conclusions) |
| `README.md` | This file |

> The dataset (`bank-full.csv`) is not included. Download it from the UCI link above and place it in the same folder as the notebook.

## Pipeline Summary

### 1. Data Preprocessing
- **Dropped `duration`:** call length is only known after the call (data leakage).
- **Missing values:** `"unknown"` converted to NaN, then imputed (median for numeric, most frequent for categorical).
- **Outliers:** clipped using the IQR rule (`balance`, `age`, `campaign`, `previous`).
- **Encoding and scaling:** one-hot encoding for categorical features, standardization for numeric features.
- **Feature selection:** `SelectKBest` (ANOVA F-test), top 20 features.
- All steps are inside a scikit-learn `Pipeline` to avoid data leakage during cross-validation.

### 2. Model Development
Three supervised models, evaluated with 5-fold stratified cross-validation:
- Decision Tree (max depth 5)
- Naive Bayes (Gaussian)
- Support Vector Machine (RBF kernel)

### 3. Model Optimization: Bagging
**Bagging** (50 Decision Trees) was chosen as the ensemble method over Boosting. Trees are high-variance and memorize noise; averaging many trees trained on different bootstrap samples cancels noise-driven errors. Boosting increases the weight of misclassified points, which on noisy data are often the noisy rows, so it risks overfitting.

### 4. Performance Analysis
Test set: 9,043 rows (80/20 stratified split, 45,211 rows total).

| Model | Accuracy | Precision | Recall | F1-score |
|---|---|---|---|---|
| Decision Tree | 0.679 | 0.213 | 0.647 | 0.321 |
| Naive Bayes | 0.872 | 0.446 | 0.388 | 0.415 |
| SVM | 0.823 | 0.340 | 0.551 | 0.421 |
| Bagging (Trees) | 0.817 | 0.330 | 0.545 | 0.411 |

Confusion matrices and a comparison bar chart are in the notebook.

### 5. Overfitting and Pruning

| Tree | Train accuracy | Test accuracy | Gap |
|---|---|---|---|
| Unpruned | 0.983 | 0.839 | 0.144 |
| Pruned (`max_depth=5`) | 0.896 | 0.893 | 0.002 |

An unpruned tree memorizes noise (high train, lower test accuracy). Pruning limits tree depth and removes noise-specific branches, which closes the train-test gap.

## Key Findings
- Accuracy is misleading: predicting "no" for everyone already gives 88.3%. Recall, precision and F1 matter more.
- SVM has the best F1 (0.421), Naive Bayes the best precision, and the Decision Tree the best recall.
- Bagging clearly improved the single Decision Tree (F1 0.321 to 0.411) but did not beat the SVM or Naive Bayes.
- Pruning reduced overfitting (train-test gap 0.144 to 0.002).

## How to Run

1. Install the requirements:
   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn jupyter
   ```
2. Download `bank-full.csv` from the [UCI repository](https://archive.ics.uci.edu/dataset/222/bank+marketing) and place it next to the notebook.
3. Open the notebook and run all cells:
   ```bash
   jupyter notebook bank_marketing_ml_pipeline.ipynb
   ```
   (Or upload both files to Google Colab and run all cells.)

## Tools and Libraries
Python, pandas, NumPy, Matplotlib, Seaborn, scikit-learn
