# ============================================================
# DIABETES PREDICTION SYSTEM - STREAMLIT APP
# Internship Project - InternPe
# Developed by Maheshwaran
# ============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn import svm
from sklearn.metrics import (
    accuracy_score, confusion_matrix,
    classification_report, roc_curve, auc
)
import warnings
warnings.filterwarnings("ignore")

# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="Diabetes Prediction System",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
    <style>
        .main-title {
            font-size: 2.2rem;
            font-weight: 700;
            color: #1a1a2e;
        }
        .risk-high {
            background-color: #ffe0e0;
            color: #c0392b;
            padding: 0.4rem 1rem;
            border-radius: 8px;
            font-weight: 600;
            font-size: 1.1rem;
        }
        .risk-low {
            background-color: #d5f5e3;
            color: #1e8449;
            padding: 0.4rem 1rem;
            border-radius: 8px;
            font-weight: 600;
            font-size: 1.1rem;
        }
        .metric-card {
            background: #f8f9fa;
            border-radius: 10px;
            padding: 1rem;
            text-align: center;
        }
        footer {visibility: hidden;}
    </style>
""", unsafe_allow_html=True)

# ============================================================
# LOAD & CACHE DATA + MODELS
# ============================================================

@st.cache_data
def load_data():
    df = pd.read_csv("diabetes.csv")
    return df

@st.cache_resource
def train_models(df):
    X = df.drop(columns="Outcome")
    Y = df["Outcome"]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, Y_train, Y_test = train_test_split(
        X_scaled, Y, test_size=0.2, stratify=Y, random_state=2
    )

    lr = LogisticRegression(max_iter=1000)
    rf = RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42)
    sv = svm.SVC(kernel="linear", probability=True)

    lr.fit(X_train, Y_train)
    rf.fit(X_train, Y_train)
    sv.fit(X_train, Y_train)

    models = {"Logistic Regression": lr, "Random Forest": rf, "SVM": sv}
    results = {}
    for name, model in models.items():
        train_acc = accuracy_score(Y_train, model.predict(X_train))
        test_acc  = accuracy_score(Y_test,  model.predict(X_test))
        cv_scores = cross_val_score(model, X_scaled, Y, cv=5)
        results[name] = {
            "model": model,
            "train_acc": train_acc,
            "test_acc": test_acc,
            "cv_mean": cv_scores.mean(),
            "cv_std": cv_scores.std(),
            "y_test": Y_test,
            "y_pred": model.predict(X_test),
            "y_prob": model.predict_proba(X_test)[:, 1]
        }

    return scaler, X_train, X_test, Y_train, Y_test, results, X.columns.tolist(), rf.feature_importances_

# ============================================================
# SIDEBAR — PATIENT INPUT
# ============================================================

st.sidebar.markdown("## 🩺 Patient Data Input")
st.sidebar.markdown("Adjust the sliders to enter patient values.")

pregnancies  = st.sidebar.slider("Pregnancies",                  0,  17,  2)
glucose      = st.sidebar.slider("Glucose (mg/dL)",              0, 200, 120)
blood_press  = st.sidebar.slider("Blood Pressure (mm Hg)",       0, 130,  70)
skin_thick   = st.sidebar.slider("Skin Thickness (mm)",          0,  99,  20)
insulin      = st.sidebar.slider("Insulin (μU/ml)",              0, 900,  80)
bmi          = st.sidebar.slider("BMI (kg/m²)",                0.0, 70.0, 28.0, step=0.1)
dpf          = st.sidebar.slider("Diabetes Pedigree Function",  0.0,  2.5,  0.4, step=0.001, format="%.3f")
age          = st.sidebar.slider("Age (years)",                  21, 100,  33)

st.sidebar.markdown("---")
st.sidebar.markdown("### Quick-load Examples")
col1, col2, col3 = st.sidebar.columns(3)
if col1.button("High Risk"):
    st.session_state["example"] = [5, 166, 72, 19, 175, 25.8, 0.587, 51]
if col2.button("Low Risk"):
    st.session_state["example"] = [1, 85, 66, 29, 0, 26.6, 0.351, 31]
if col3.button("Moderate"):
    st.session_state["example"] = [3, 130, 78, 23, 140, 32.0, 0.560, 45]

# Use session state values if example was loaded
if "example" in st.session_state:
    e = st.session_state["example"]
    pregnancies, glucose, blood_press, skin_thick = e[0], e[1], e[2], e[3]
    insulin, bmi, dpf, age = e[4], e[5], e[6], e[7]

input_data = np.array([[pregnancies, glucose, blood_press, skin_thick,
                         insulin, bmi, dpf, age]])

model_choice = st.sidebar.selectbox(
    "Prediction Model",
    ["Random Forest", "Logistic Regression", "SVM"]
)

predict_btn = st.sidebar.button("🔍 Predict", use_container_width=True, type="primary")

# ============================================================
# MAIN AREA
# ============================================================

st.markdown('<p class="main-title">🧪 Diabetes Prediction System</p>', unsafe_allow_html=True)
st.markdown("**Pima Indians Diabetes Dataset · 768 patients · 3 ML Models**")
st.markdown("---")

# Load
try:
    df = load_data()
except FileNotFoundError:
    st.error("⚠️ `diabetes.csv` not found. Place it in the same folder as this script.")
    st.stop()

scaler, X_train, X_test, Y_train, Y_test, results, feature_names, feat_imp = train_models(df)

# ============================================================
# TABS
# ============================================================

tab1, tab2, tab3, tab4 = st.tabs(["🔬 Prediction", "📊 Model Performance", "📈 Data Insights", "⚙️ Feature Importance"])

# ─── TAB 1: PREDICTION ───────────────────────────────────────
with tab1:
    st.subheader("Patient Summary")

    col_a, col_b, col_c, col_d = st.columns(4)
    col_a.metric("Pregnancies", pregnancies)
    col_b.metric("Glucose",     f"{glucose} mg/dL")
    col_c.metric("Blood Pressure", f"{blood_press} mm Hg")
    col_d.metric("BMI",         f"{bmi:.1f} kg/m²")

    col_e, col_f, col_g, col_h = st.columns(4)
    col_e.metric("Skin Thickness", f"{skin_thick} mm")
    col_f.metric("Insulin",     f"{insulin} μU/ml")
    col_g.metric("DPF",         f"{dpf:.3f}")
    col_h.metric("Age",         f"{age} yrs")

    st.markdown("---")

    if predict_btn:
        std_input = scaler.transform(input_data)
        chosen_model = results[model_choice]["model"]

        prediction = chosen_model.predict(std_input)[0]
        probability = chosen_model.predict_proba(std_input)[0][1]
        pct = round(probability * 100, 1)

        col_res, col_prob = st.columns([1, 2])

        with col_res:
            st.markdown("### Result")
            if prediction == 1:
                st.markdown('<span class="risk-high">⚠ Diabetic</span>', unsafe_allow_html=True)
            else:
                st.markdown('<span class="risk-low">✅ Non-Diabetic</span>', unsafe_allow_html=True)
            st.markdown(f"**Model used:** {model_choice}")
            st.markdown(f"**Confidence:** `{pct}%`")

        with col_prob:
            st.markdown("### Probability Breakdown")
            fig_prob, ax = plt.subplots(figsize=(5, 1.2))
            ax.barh(["Non-Diabetic", "Diabetic"],
                    [1 - probability, probability],
                    color=["#2ecc71", "#e74c3c"], height=0.4)
            ax.set_xlim(0, 1)
            ax.set_xlabel("Probability")
            ax.axvline(0.5, color="gray", linestyle="--", linewidth=0.8)
            fig_prob.tight_layout()
            st.pyplot(fig_prob)
            plt.close()

        # All models comparison
        st.markdown("### All Models Comparison")
        rows = []
        for name, res in results.items():
            prob_val = res["model"].predict_proba(scaler.transform(input_data))[0][1]
            pred_val = res["model"].predict(scaler.transform(input_data))[0]
            label = "Diabetic ⚠" if pred_val == 1 else "Non-Diabetic ✅"
            rows.append({"Model": name, "Prediction": label, "Probability": f"{prob_val*100:.1f}%", "Test Accuracy": f"{res['test_acc']*100:.1f}%"})
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        # Clinical note
        st.info(
            "⚕️ **Disclaimer:** This is an educational ML demonstration. "
            "Not for clinical use. Always consult a qualified healthcare professional."
        )
    else:
        st.info("👈 Adjust the sliders in the sidebar and click **Predict** to see the result.")

# ─── TAB 2: MODEL PERFORMANCE ────────────────────────────────
with tab2:
    st.subheader("Model Accuracy Overview")

    names = list(results.keys())
    train_accs = [results[n]["train_acc"] * 100 for n in names]
    test_accs  = [results[n]["test_acc"]  * 100 for n in names]
    cv_means   = [results[n]["cv_mean"]   * 100 for n in names]

    col1, col2, col3 = st.columns(3)
    for col, name in zip([col1, col2, col3], names):
        col.metric(
            name,
            f"{results[name]['test_acc']*100:.1f}%",
            f"CV: {results[name]['cv_mean']*100:.1f}% ± {results[name]['cv_std']*100:.1f}%"
        )

    # Bar chart
    fig_acc, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(names))
    w = 0.25
    ax.bar(x - w, train_accs, w, label="Train",    color="#3498db")
    ax.bar(x,     test_accs,  w, label="Test",     color="#2ecc71")
    ax.bar(x + w, cv_means,   w, label="CV (5-fold)", color="#9b59b6")
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Model Accuracy Comparison")
    ax.set_ylim(60, 100)
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig_acc.tight_layout()
    st.pyplot(fig_acc)
    plt.close()

    # ROC Curves
    st.subheader("ROC Curves")
    fig_roc, ax = plt.subplots(figsize=(7, 5))
    colors = ["#3498db", "#e74c3c", "#2ecc71"]
    for (name, res), color in zip(results.items(), colors):
        fpr, tpr, _ = roc_curve(res["y_test"], res["y_prob"])
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, color=color, label=f"{name} (AUC = {roc_auc:.3f})", linewidth=2)
    ax.plot([0, 1], [0, 1], "k--", linewidth=1)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves — All Models")
    ax.legend()
    ax.grid(alpha=0.3)
    fig_roc.tight_layout()
    st.pyplot(fig_roc)
    plt.close()

    # Confusion Matrices
    st.subheader("Confusion Matrices")
    fig_cm, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, (name, res) in zip(axes, results.items()):
        cm = confusion_matrix(res["y_test"], res["y_pred"])
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                    xticklabels=["No Diabetes", "Diabetes"],
                    yticklabels=["No Diabetes", "Diabetes"])
        ax.set_title(name)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
    fig_cm.tight_layout()
    st.pyplot(fig_cm)
    plt.close()

    # Classification Reports
    st.subheader("Classification Reports")
    for name, res in results.items():
        with st.expander(f"📋 {name} — Full Report"):
            report = classification_report(res["y_test"], res["y_pred"],
                                           target_names=["No Diabetes", "Diabetes"])
            st.code(report)

# ─── TAB 3: DATA INSIGHTS ────────────────────────────────────
with tab3:
    st.subheader("Dataset Overview")
    col_a, col_b, col_c = st.columns(3)
    col_a.metric("Total Records", len(df))
    col_b.metric("Diabetic", int(df["Outcome"].sum()))
    col_c.metric("Non-Diabetic", int((df["Outcome"] == 0).sum()))

    # Outcome distribution
    fig_dist, axes = plt.subplots(1, 2, figsize=(10, 4))
    df["Outcome"].value_counts().plot(kind="bar", color=["#2ecc71", "#e74c3c"],
                                       ax=axes[0], edgecolor="white")
    axes[0].set_title("Outcome Distribution")
    axes[0].set_xticklabels(["Non-Diabetic", "Diabetic"], rotation=0)
    axes[0].set_ylabel("Count")
    axes[0].grid(axis="y", alpha=0.3)

    axes[1].pie(df["Outcome"].value_counts(), labels=["Non-Diabetic", "Diabetic"],
                autopct="%1.1f%%", colors=["#2ecc71", "#e74c3c"], startangle=90)
    axes[1].set_title("Outcome Proportion")
    fig_dist.tight_layout()
    st.pyplot(fig_dist)
    plt.close()

    # Correlation heatmap
    st.subheader("Feature Correlation Heatmap")
    fig_heat, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(df.corr(), annot=True, cmap="coolwarm", fmt=".2f", ax=ax,
                linewidths=0.5, square=True)
    ax.set_title("Correlation Matrix")
    fig_heat.tight_layout()
    st.pyplot(fig_heat)
    plt.close()

    # Feature distributions by outcome
    st.subheader("Feature Distributions by Outcome")
    num_features = [c for c in df.columns if c != "Outcome"]
    fig_box, axes = plt.subplots(2, 4, figsize=(16, 7))
    axes = axes.flatten()
    for i, feat in enumerate(num_features):
        df.boxplot(column=feat, by="Outcome", ax=axes[i],
                   boxprops=dict(color="#3498db"),
                   medianprops=dict(color="#e74c3c"))
        axes[i].set_title(feat, fontsize=10)
        axes[i].set_xlabel("Outcome (0=No, 1=Yes)")
        axes[i].set_ylabel("")
    plt.suptitle("")
    fig_box.suptitle("Feature Distributions: Diabetic vs Non-Diabetic", fontsize=12)
    fig_box.tight_layout()
    st.pyplot(fig_box)
    plt.close()

    st.subheader("Mean Values by Outcome")
    st.dataframe(
        df.groupby("Outcome").mean().T.rename(columns={0: "Non-Diabetic", 1: "Diabetic"}).round(2),
        use_container_width=True
    )

# ─── TAB 4: FEATURE IMPORTANCE ───────────────────────────────
with tab4:
    st.subheader("Random Forest Feature Importance")

    fi_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": feat_imp
    }).sort_values("Importance", ascending=True)

    fig_fi, ax = plt.subplots(figsize=(8, 5))
    bars = ax.barh(fi_df["Feature"], fi_df["Importance"],
                   color=plt.cm.RdYlGn(fi_df["Importance"] / fi_df["Importance"].max()))
    ax.set_xlabel("Importance Score")
    ax.set_title("Feature Importance — Random Forest")
    for bar, val in zip(bars, fi_df["Importance"]):
        ax.text(val + 0.002, bar.get_y() + bar.get_height() / 2,
                f"{val:.3f}", va="center", fontsize=9)
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    fig_fi.tight_layout()
    st.pyplot(fig_fi)
    plt.close()

    st.markdown("### Interpretation")
    top3 = fi_df.sort_values("Importance", ascending=False).head(3)["Feature"].tolist()
    st.success(f"🔑 **Top 3 most important features:** {', '.join(top3)}")
    st.info(
        "**Glucose** is typically the strongest predictor — elevated blood sugar "
        "directly indicates impaired glucose metabolism. **BMI** reflects obesity-linked "
        "insulin resistance. **Age** increases risk due to declining pancreatic function."
    )
    st.dataframe(
        fi_df.sort_values("Importance", ascending=False).reset_index(drop=True).round(4),
        use_container_width=True, hide_index=True
    )

# ============================================================
# FOOTER
# ============================================================
st.markdown("---")
st.markdown(
    "**Diabetes Prediction System** · Developed by Maheshwaran · InternPe Internship Project · "
    "Dataset: Pima Indians Diabetes (UCI ML Repository)"
)
