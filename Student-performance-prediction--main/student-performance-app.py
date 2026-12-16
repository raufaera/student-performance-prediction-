# student-performance-app.py
import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

# =====================
# Load Model + Defaults
# =====================
artifact = joblib.load("student_performance_model.pkl")
model = artifact["pipeline"]
schema = artifact["feature_schema"]
defaults = artifact["defaults"]
quick_features = artifact["quick_features"]

# Load dataset (for visualizations)
df = pd.read_csv("student-mat.csv", sep=";")

# =====================
# Streamlit App Layout
# =====================
st.set_page_config(page_title="🎓 Student Performance Prediction", layout="wide")
st.title("🎓 Student Performance Prediction App")

tab1, tab2 = st.tabs(["🔮 Prediction", "📊 Data Visualization"])

# ---- PREDICTION TAB ----
with tab1:
    st.header("Enter Student Details")

    inputs = {}
    col1, col2, col3 = st.columns(3)
    for i, feat in enumerate(quick_features):
        default_val = defaults[feat]
        with [col1, col2, col3][i % 3]:
            if isinstance(default_val, (int, float)):
                inputs[feat] = st.number_input(
                    feat, value=float(default_val), step=1.0
                )
            else:
                inputs[feat] = st.text_input(feat, value=str(default_val))

    if st.button("🚀 Predict Final Grade"):
        # Fill missing features with defaults
        full_input = {c: defaults[c] for c in schema}
        full_input.update(inputs)

        new_df = pd.DataFrame([full_input])
        prediction = model.predict(new_df)[0]
        st.success(f"🎯 Predicted Final Grade (G3): **{prediction:.2f}**")

# ---- VISUALIZATION TAB ----
with tab2:
    st.header("📊 Insights & Visualizations")

    st.subheader("Distribution of Final Grades")
    fig, ax = plt.subplots(figsize=(8,5))
    sns.histplot(df['G3'], bins=15, kde=True, color="skyblue", ax=ax)
    ax.set_xlabel("Final Grade (G3)")
    ax.set_ylabel("Count")
    st.pyplot(fig)

    st.subheader("Study Time vs Final Grade")
    fig, ax = plt.subplots(figsize=(8,5))
    sns.boxplot(x='studytime', y='G3', data=df, palette="Set2", ax=ax)
    st.pyplot(fig)

    st.subheader("Correlation Heatmap")
    fig, ax = plt.subplots(figsize=(10,7))
    corr = df.select_dtypes(exclude="object").corr()
    sns.heatmap(corr, annot=False, cmap="coolwarm", ax=ax)
    st.pyplot(fig)
    # Optional: Feature importance (if RandomForest supports it)
    if hasattr(model.named_steps["model"], "feature_importances_"):
        st.subheader("Feature Importances")

        # Get feature names safely from ColumnTransformer
        preprocess = model.named_steps["preprocess"]

        feature_names = []
        for name, transformer, cols in preprocess.transformers_:
            if name == "cat":
                ohe = transformer
                try:
                    ohe_features = ohe.get_feature_names_out(cols)
                except:
                    ohe_features = cols  # fallback
                feature_names.extend(ohe_features)
            elif name == "num":
                feature_names.extend(cols)

        importances = model.named_steps["model"].feature_importances_

        # Align feature names with importances
        feat_imp = pd.DataFrame({
            "feature": feature_names[: len(importances)],
            "importance": importances
        })

        feat_imp = feat_imp.sort_values(by="importance", ascending=False).head(15)

        fig, ax = plt.subplots(figsize=(10, 5))
        sns.barplot(x="importance", y="feature", data=feat_imp, palette="viridis", ax=ax)
        st.pyplot(fig)

    