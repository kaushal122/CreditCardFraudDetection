# Credit Card Fraud Detection

## Problem Statement
Credit card fraud causes significant financial losses worldwide, and the data is inherently challenging: fraudulent transactions are extremely rare compared to legitimate ones. This project builds and compares machine learning models to detect fraudulent transactions, with a focus on handling severe class imbalance.

## Dataset
- **Source**: [Kaggle - Credit Card Fraud Detection](https://www.kaggle.com/mlg-ulb/creditcardfraud)
- **Size**: 284,807 transactions made by European cardholders over two days in September 2013
- **Class balance**: 492 fraudulent transactions (0.17%) vs 284,315 legitimate (99.83%)
- **Features**: 28 anonymized, PCA-transformed numerical features (V1-V28), plus `Amount` and `Time`
- **Target**: `Class` (1 = fraud, 0 = legitimate)

## Approach

### 1. Exploratory Data Analysis
- Verified no missing values
- Visualized class distribution, confirming severe imbalance (0.17% fraud)
- Analyzed `Amount` distribution and a correlation heatmap to understand feature relationships and identify which features correlate most strongly with `Class`

### 2. Data Preparation
- Scaled `Amount` and `Time` using `StandardScaler` (V1-V28 were already PCA-transformed and on a comparable scale)
- Split data into train (70%) and test (30%) sets using stratified sampling (`stratify=y`) to preserve the 0.17% fraud ratio in both sets

### 3. Handling Class Imbalance
Two resampling techniques were applied to the **training data only** (test set left untouched to ensure realistic evaluation):
- **RandomUnderSampler**: randomly removed majority-class (non-fraud) samples until both classes were balanced (344 vs 344)
- **SMOTE**: generated synthetic minority-class (fraud) samples to match the majority class (199,020 vs 199,020), preserving all original data

### 4. Model Training & Evaluation
Trained and evaluated the following models, comparing precision, recall, F1-score, and ROC-AUC on the (imbalanced) test set:
- Logistic Regression (baseline, no resampling)
- Logistic Regression + RandomUnderSampler
- Logistic Regression + SMOTE
- Random Forest + SMOTE

Accuracy was deliberately not used as the primary metric, as it is misleading on a 99.83%/0.17% imbalanced dataset.

## Results

| Model | Precision (Fraud) | Recall (Fraud) | F1 (Fraud) | ROC-AUC |
|---|---|---|---|---|
| Logistic Regression (baseline) | 0.86 | 0.61 | 0.72 | 0.956 |
| Logistic Regression + Undersampling | 0.06 | 0.89 | 0.12 | 0.971 |
| Logistic Regression + SMOTE | 0.06 | 0.88 | 0.12 | 0.966 |
| **Random Forest + SMOTE** | **0.85** | **0.78** | **0.81** | 0.949 |

## Key Findings
- The dataset is severely imbalanced (0.17% fraud), making accuracy a misleading evaluation metric for this problem.
- Resampling techniques (undersampling and SMOTE) significantly improved recall for Logistic Regression (61% → ~88-89%), but caused a severe precision collapse (86% → 6%). This is because Logistic Regression's linear decision boundary could not separate the classes cleanly even after balancing, leading to a large number of false positives.
- **Random Forest + SMOTE achieved the best overall balance**, improving recall from 61% (baseline) to 78% while maintaining precision near 85% — resulting in the best F1-score (0.81) among all models tested. Its non-linear decision boundary handled the resampled data far more effectively than the linear model.
- **Top features driving fraud predictions** (by Random Forest feature importance): V14, V10, V4, V17, and V12 — with V14 standing out as by far the most influential, more than double the importance of the next highest feature. This is consistent with patterns observed in prior analyses of this dataset.

## Tech Stack
- Python
- pandas, numpy
- scikit-learn
- imbalanced-learn (SMOTE, RandomUnderSampler)
- matplotlib, seaborn

## How to Run
1. Clone this repository
2. Install dependencies:
   ```bash
   pip install pandas numpy scikit-learn matplotlib seaborn imbalanced-learn kagglehub
   ```
3. Run the notebook (`fraud_detection.ipynb`) — it downloads the dataset automatically via `kagglehub`

## Future Improvements
- Hyperparameter tuning (GridSearchCV/RandomizedSearchCV) for Random Forest
- Try XGBoost and compare against Random Forest
- Threshold tuning to further optimize the precision-recall trade-off for a specific business cost function (e.g., cost of a missed fraud vs. cost of a false alarm)
- Cross-validation for more robust performance estimates