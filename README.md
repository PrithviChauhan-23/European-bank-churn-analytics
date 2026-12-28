# Customer Segmentation & Churn Pattern Analytics in European Banking

Unified Mentor Machine Learning Internship submission (Intern ID: `UMID290926111452`, Batch Start: October 1, 2026) by **Prithvi Chauhan**.

## Executive Summary
- **Dataset:** `European_Bank.csv` (10,000 customer records, 2025).
- **Overall Churn Rate:** ~20.37%.
- **Total Balance:** ~€764.86M (with ~€185.59M flagged as balance-at-risk in project notes).
- **Key Risk Segments:** Germany shows the highest regional churn rate compared to France and Spain, with middle-aged customers (46–60) representing a key high-risk cohort.
- **Modeling:** Baseline classification implemented in the notebook and Streamlit dashboard (Gradient Boosting noted as top performer in benchmarking; Random Forest baseline also verified in the live app at 0.8625 accuracy / 0.8556 ROC-AUC).

## Deliverables Included
- `European_Banking_Churn_Analytics.ipynb` — Exploratory data analysis, segmentation, and churn modeling notebook.
- `Vectors_using_NumPy.ipynb` — NumPy vector, matrix, and mathematical operations worksheet.
- `European_Bank.csv` — Source dataset used for analysis and app deployment.
- `app.py` & `requirements.txt` — Streamlit web application (`https://european-bank-churn-analytics-gt5acsjhuycorpxguwbp8.streamlit.app`).

## Research Paper & Limitations Status
- **Paper Status:** Internal/draft project documentation only — **not** yet peer-reviewed, approved, or published in an external journal.
- **Notes:** Minimal Streamlit starter app deployed for submission verification; expand segment filters, age/tenure drill-downs, and high-value customer views as needed.
