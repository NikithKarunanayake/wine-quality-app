import streamlit as st
import pandas as pd
import pickle
import plotly.express as px
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

# Load the trained best model
model = pickle.load(open("model.pkl", "rb"))

# Load dataset
df = pd.read_csv("winequality-red.csv")

st.set_page_config(page_title="Wine Quality Prediction", layout="wide")

# Sidebar navigation
page = st.sidebar.selectbox("Navigate", ["Data Exploration", "Visualization", "Prediction", "Model Performance"])

# 1. Data Exploration Page
if page == "Data Exploration":
    st.title("📊 Wine Quality Dataset")
    st.write("Shape of dataset:", df.shape)
    st.write(df.head())
    st.write(df.describe())
    if st.checkbox("Show raw data"):
        st.write(df)

# 2. Visualization Page
elif page == "Visualization":
    st.title("📈 Data Visualization")
    feature = st.selectbox("Choose feature to visualize", df.columns)
    fig = px.histogram(df, x=feature, color="quality", title=f"{feature} distribution by wine quality")
    st.plotly_chart(fig, use_container_width=True)

# 3. Prediction Page
elif page == "Prediction":
    st.title("🍷 Wine Quality Prediction")
    st.write("Enter the wine chemical properties:")

    # Create input fields for all features
    inputs = []
    for col in df.columns[:-1]:  # exclude 'quality'
        value = st.number_input(f"{col}", float(df[col].min()), float(df[col].max()), float(df[col].mean()))
        inputs.append(value)

    if st.button("Predict Quality"):
        prediction = model.predict([inputs])
        st.success(f"Predicted Wine Quality: {prediction[0]}")

# 4. Model Performance Page
elif page == "Model Performance":
    st.title("📋 Model Performance & Comparison")

    # Features and target
    X = df.drop('quality', axis=1)
    y = df['quality']

    # Train Random Forest
    rf = RandomForestClassifier(random_state=42)
    rf.fit(X, y)
    rf_pred = rf.predict(X)

    # Train Logistic Regression
    lr = LogisticRegression(max_iter=500)
    lr.fit(X, y)
    lr_pred = lr.predict(X)

    # Create comparison table with metrics
    comparison_df = pd.DataFrame({
        "Model": ["Random Forest", "Logistic Regression"],
        "Accuracy": [
            accuracy_score(y, rf_pred),
            accuracy_score(y, lr_pred)
        ],
        "Precision (Macro)": [
            precision_score(y, rf_pred, average='macro', zero_division=0),
            precision_score(y, lr_pred, average='macro', zero_division=0)
        ],
        "Recall (Macro)": [
            recall_score(y, rf_pred, average='macro', zero_division=0),
            recall_score(y, lr_pred, average='macro', zero_division=0)
        ],
        "F1-Score (Macro)": [
            f1_score(y, rf_pred, average='macro', zero_division=0),
            f1_score(y, lr_pred, average='macro', zero_division=0)
        ]
    })

    st.write("### Model Comparison Metrics")
    st.table(comparison_df)

    # Confusion matrix for the model in use
    y_pred = model.predict(X)
    cm = confusion_matrix(y, y_pred)
    st.write(f"### Confusion Matrix (Best Model in Use)")
    fig, ax = plt.subplots()
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    st.pyplot(fig)