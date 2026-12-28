import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score

st.set_page_config(page_title="European Bank Churn Analytics", layout="wide")
st.title("European Bank Customer Churn & Segmentation")

df = pd.read_csv("European_Bank.csv")
target = "Exited" if "Exited" in df.columns else df.columns[-1]

col1, col2, col3 = st.columns(3)
col1.metric("Customers", f"{len(df):,}")
col2.metric("Churn Rate", f"{df[target].mean():.2%}")
bal_col = next((c for c in ["Balance", "balance", "Deposits"] if c in df.columns), None)
col3.metric("Total Balance", f"{df[bal_col].sum():,.2f}" if bal_col else "N/A")

st.subheader("Sample Data")
st.dataframe(df.head(20), use_container_width=True)

geo_col = next((c for c in ["Geography", "Country", "Region"] if c in df.columns), None)
if geo_col:
    st.subheader(f"Churn Rate by {geo_col}")
    st.bar_chart(df.groupby(geo_col)[target].mean())

if st.button("Train Baseline Churn Model"):
    drop_cols = [c for c in ["RowNumber", "CustomerId", "Surname", target] if c in df.columns]
    X = pd.get_dummies(df.drop(columns=drop_cols), drop_first=True)
    y = df[target]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    clf = RandomForestClassifier(n_estimators=150, random_state=42)
    clf.fit(X_train, y_train)
    preds = clf.predict(X_test)
    probs = clf.predict_proba(X_test)[:, 1]
    st.success(
        f"Accuracy: {accuracy_score(y_test, preds):.4f} | ROC-AUC: {roc_auc_score(y_test, probs):.4f}"
    )
