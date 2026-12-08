# Online Shoppers Purchasing Intention

**CS-430-01 Machine Learning: Final Project**
[Your Name] | December 7, 2026

## Overview

This project uses browsing-session data from an online store to predict whether a session ends in a purchase (`Revenue = True`). The research question is:

> How well can browsing behavior predict whether an online shopping session ends in a purchase, and how much of that accuracy depends on `PageValues`?

Every model was run twice, with and without `PageValues`, on the same train/test split.

## Files

| File | Description |
|---|---|
| `Final_Project_Notebook_Outline.ipynb` | Google Colab notebook with all code, plots and written interpretation |
| `CS430_Online_Shoppers_Project_Report.docx` | Written project report (introduction, dataset information, questions and answers, discussion) |
| `online_shoppers_intention.csv` | Dataset (12,330 sessions, 18 columns). Not included here; the notebook loads it from the Colab session |
| `README.md` | This file |

## How to Run

1. Open the notebook in Google Colab.
2. Upload `online_shoppers_intention.csv` to the Colab session and make sure the path in the first code cell matches the uploaded file name.
3. Run all cells from top to bottom.

Libraries used: `pandas`, `numpy`, `matplotlib`, `seaborn` and `scikit-learn`. All are preinstalled in Colab.

## Data

- 12,330 sessions and 18 columns, with no missing values
- Target: `Revenue` (15.5% purchases, 84.5% non-purchases)
- 125 exact duplicate rows were removed, leaving 12,205 sessions
- Data covers 10 months (no January or April)

## Method

- One stratified 80/20 train/test split (`random_state=42`)
- Preprocessing in a `ColumnTransformer` inside each `Pipeline`, fitted on training data only: `log(1 + x)` and scaling for counts, durations and `PageValues`; scaling for rates; one-hot encoding for categories
- Baselines: `DummyClassifier` (most frequent and stratified)
- Models: Logistic Regression, Decision Tree (tuned with `GridSearchCV`) and Support Vector Classifier
- Metrics: precision, recall and F1 for the purchase class, confusion matrices and 5-fold cross-validation F1 (accuracy is misleading on this imbalanced target)
- Interpretation: permutation importance, coefficients, and an error analysis by visitor type

## Key Results

| Model | PageValues | Precision | Recall | F1 |
|---|---|---|---|---|
| Baseline (stratified) | n/a | 0.164 | 0.165 | 0.164 |
| Logistic Regression | With | 0.560 | 0.817 | 0.665 |
| Logistic Regression | Without | 0.277 | 0.772 | 0.408 |
| Decision Tree (tuned) | With | 0.508 | 0.861 | 0.639 |
| Decision Tree (tuned) | Without | 0.282 | 0.683 | 0.399 |
| SVC | With | 0.532 | 0.851 | 0.655 |
| SVC | Without | 0.286 | 0.767 | 0.417 |

Final model: Logistic Regression without `PageValues`. It found 295 of 382 buyers in the test set, but only about 28% of the sessions it flagged actually bought. Removing `PageValues` lowered F1 by roughly 0.24 to 0.26 for every model.

## Limitations

- Results show patterns, not causes.
- Features such as exit and bounce rates are computed from the whole session, so the model is not shown to predict during a visit.
- The data covers one store over 10 months and may not generalize to other stores, months or years.
- The model flags new visitors far more often than returning visitors.

## Use of AI

I used AI tools while working on this project:

- **Gemini in Google Colab** (the standard, built-in Gemini assistant): used to help format the notebook and to help write some of the code.
- **Claude (Anthropic)**: used to draft and format the written project report from my notebook and its results.

[Optional: list which notebook sections used Gemini-suggested code.]
