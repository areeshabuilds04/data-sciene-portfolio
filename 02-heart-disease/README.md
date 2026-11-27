# Heart Disease Risk Prediction (End-to-End Machine Learning)

An end-to-end clinical classification pipeline built with **Python** and **Scikit-Learn** to predict the presence of heart disease from patient diagnostic records, emphasizing **zero data leakage**, **hyperparameter optimization**, and **medical decision threshold tuning**.

---

## Project Highlights & Results

| Metric | Validation (`X_train` 5-Fold CV) | Final Test Set (`X_test`, 54 Unseen Patients) |
| :--- | :---: | :---: |
| **Recall (Sensitivity)** | `83.3%` | **`91.7%`** (`22 / 24` sick patients caught) |
| **Precision** | `78.4%` | **`78.6%`** (`22 / 28` flagged patients positive) |
| **F1 Score** | `0.808` | **`0.846`** |
| **ROC-AUC** | — | **`0.910`** |

* **Champion Model:** Tuned Logistic Regression (`C = 0.1`)
* **Clinical Decision Threshold:** Lowered from default `0.50` to **`0.40`** to minimize dangerous False Negatives (missed heart disease cases), catching **22 out of 24** actual positive patients on unseen test data.

---

## End-to-End Engineering Workflow

1. **Data Splitting & Leakage Prevention:** Performed a stratified train/test split (`80%` train / `20%` test) upfront, keeping `X_test` completely locked until final evaluation.
2. **Preprocessing Pipeline (`ColumnTransformer` + `Pipeline`):**
   * Handled missing values, feature scaling (`StandardScaler`), and categorical encoding (`OneHotEncoder`) strictly inside a Scikit-Learn `Pipeline` fit only on training folds.
3. **Model Benchmarking (5-Fold Cross-Validation):**
   * Evaluated Logistic Regression, Support Vector Machine (SVM), Random Forest, and Decision Tree using **F1 Score** as the primary metric.
4. **Hyperparameter Tuning (`GridSearchCV`):**
   * Optimized regularization strength (`C = 0.1`) for Logistic Regression (`0.8305` CV F1) and kernel parameters (`C = 1, gamma = 0.01`) for SVM (`0.8148` CV F1).
5. **Error Analysis & Clinical Threshold Tuning:**
   * Analyzed out-of-fold probability predictions (`cross_val_predict`) and confusion matrices across cutoffs (`0.30`–`0.50`), selecting **`0.40`** as the safest clinical trade-off between Recall and Precision.
6. **Final Unseen Evaluation:**
   * Evaluated the locked pipeline once on `X_test`, achieving **`0.91` ROC-AUC**, **`91.7%` Recall**, and **`0.846` F1 Score**.

---

## Tech Stack
* **Language:** Python
* **Libraries:** Scikit-Learn, Pandas, NumPy, Matplotlib / Seaborn
