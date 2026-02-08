import streamlit as st
import pandas as pd
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, r2_score, mean_squared_error
import numpy as np

# ======================================================
# PAGE CONFIG
# ======================================================
st.set_page_config(page_title="Decision Tree – Structured", layout="wide")

# ======================================================
# BACKGROUND STYLE
# ======================================================
st.markdown("""
<style>
.stApp {
    background: linear-gradient(to bottom right, #f1f8e9, #ffffff);
}
.section {
    background-color: #ffffff;
    padding: 18px;
    border-radius: 10px;
    margin-bottom: 20px;
    box-shadow: 0px 2px 6px rgba(0,0,0,0.08);
}
h1, h2 {
    color: #1b5e20;
}
</style>
""", unsafe_allow_html=True)

st.title("🌳 Decision Tree Analysis (Housing Dataset)")
st.caption("Pre-Pruning and Post-Pruning using your dataset")

# ======================================================
# 1️⃣ DATASET
# ======================================================
st.markdown("<div class='section'>", unsafe_allow_html=True)
st.header("1️⃣ Dataset")

df = pd.read_csv("housing.csv")

st.subheader("Top 5 Rows of Dataset")
st.dataframe(df.head())

st.write("**Dataset Shape:**", df.shape)
st.write("**Columns:**", list(df.columns))
st.markdown("</div>", unsafe_allow_html=True)

# ======================================================
# 2️⃣ MODEL SELECTION
# ======================================================
st.markdown("<div class='section'>", unsafe_allow_html=True)
st.header("2️⃣ Model Selection")

c1, c2 = st.columns(2)
with c1:
    model_type = st.selectbox("Select Model Type", ["Regressor", "Classifier"])
with c2:
    pruning_type = st.radio(
        "Select Pruning Method",
        ["Pre-Pruning", "Post-Pruning"],
        horizontal=True
    )

st.markdown("</div>", unsafe_allow_html=True)

# ======================================================
# DATA PREPARATION (FROM YOUR NOTEBOOK)
# ======================================================
X = df.drop(columns=["median_house_value", "ocean_proximity"])
y = df["median_house_value"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ======================================================
# 3️⃣ ADJUSTMENTS
# ======================================================
st.markdown("<div class='section'>", unsafe_allow_html=True)
st.header("3️⃣ Adjustments")

c1, c2, c3 = st.columns(3)
with c1:
    max_depth = st.slider("Max Depth", 1, 25, 5)
with c2:
    min_samples_split = st.slider("Min Samples Split", 2, 30, 10)
with c3:
    min_samples_leaf = st.slider("Min Samples Leaf", 1, 20, 5)

ccp_alpha = st.slider(
    "CCP Alpha (Post-Pruning)",
    0.0, 0.05, 0.0, step=0.001
)

st.markdown("</div>", unsafe_allow_html=True)

# ======================================================
# 4️⃣ MODEL TRAINING
# ======================================================
if model_type == "Regressor":
    if pruning_type == "Pre-Pruning":
        model = DecisionTreeRegressor(
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            random_state=42
        )
    else:
        model = DecisionTreeRegressor(
            ccp_alpha=ccp_alpha,
            random_state=42
        )
else:
    if pruning_type == "Pre-Pruning":
        model = DecisionTreeClassifier(
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            random_state=42
        )
    else:
        model = DecisionTreeClassifier(
            ccp_alpha=ccp_alpha,
            random_state=42
        )

model.fit(X_train, y_train)

# ======================================================
# 5️⃣ METRICS (ACCURACY INCLUDED ✅)
# ======================================================
st.markdown("<div class='section'>", unsafe_allow_html=True)
st.header("4️⃣ Metrics")

y_train_pred = model.predict(X_train)
y_test_pred = model.predict(X_test)

if model_type == "Regressor":
    train_r2 = r2_score(y_train, y_train_pred)
    test_r2 = r2_score(y_test, y_test_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))

    m1, m2, m3 = st.columns(3)
    m1.metric("Train R²", round(train_r2, 4))
    m2.metric("Test R²", round(test_r2, 4))
    m3.metric("RMSE", round(rmse, 2))

else:
    train_acc = accuracy_score(y_train, y_train_pred)
    test_acc = accuracy_score(y_test, y_test_pred)

    m1, m2 = st.columns(2)
    m1.metric("Training Accuracy", round(train_acc, 4))
    m2.metric("Testing Accuracy", round(test_acc, 4))

st.markdown("</div>", unsafe_allow_html=True)

# ======================================================
# 6️⃣ FINAL MODEL SUMMARY
# ======================================================
st.markdown("<div class='section'>", unsafe_allow_html=True)
st.header("5️⃣ Final Model Summary")

st.write("**Model Type:**", model_type)
st.write("**Pruning Method:**", pruning_type)
st.write("**Tree Depth:**", model.get_depth())
st.write("**Number of Leaves:**", model.get_n_leaves())

st.markdown("</div>", unsafe_allow_html=True)
