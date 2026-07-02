import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_score
from sklearn.metrics import mean_absolute_error, r2_score

st.set_page_config(
    page_title="Tech Salary Predictor",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
/* ── Base ───────────────────────────── */
html, body, [data-testid="stAppViewContainer"] {
    background: #0f1117;
    color: #e8eaf0;
}
[data-testid="stSidebar"] {
    background: #161b27;
    border-right: 1px solid #2a2f3e;
}
[data-testid="stSidebar"] * { color: #c9ccd6 !important; }

/* ── Cards ──────────────────────────── */
.metric-card {
    background: #1a1f2e;
    border: 1px solid #2a2f3e;
    border-radius: 10px;
    padding: 20px 24px;
    margin-bottom: 12px;
}
.metric-card h3 { color: #7b8cde; margin: 0 0 4px; font-size: 0.78rem; letter-spacing: .08em; text-transform: uppercase; }
.metric-card .value { color: #e8eaf0; font-size: 1.6rem; font-weight: 700; }

/* ── Prediction result ──────────────── */
@keyframes slideUp {
    from { opacity: 0; transform: translateY(18px); }
    to   { opacity: 1; transform: translateY(0); }
}
.prediction-box {
    background: linear-gradient(135deg, #1e2a4a 0%, #162040 100%);
    border: 1px solid #3d5afe44;
    border-radius: 14px;
    padding: 32px;
    text-align: center;
    animation: slideUp 0.45s cubic-bezier(.22,.68,0,1.2);
    margin-top: 16px;
}
.prediction-box .label { color: #7b8cde; font-size: 0.8rem; letter-spacing: .1em; text-transform: uppercase; }
.prediction-box .salary { font-size: 3rem; font-weight: 800; color: #64b5f6; line-height: 1.15; }
.prediction-box .sub { color: #8892a4; font-size: 0.85rem; margin-top: 6px; }

/* ── Buttons ────────────────────────── */
[data-testid="stButton"] button {
    background: #3d5afe !important;
    color: #fff !important;
    border: none !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
    letter-spacing: .04em !important;
    padding: 10px 0 !important;
    transition: background .2s;
}
[data-testid="stButton"] button:hover { background: #536dfe !important; }

/* ── Section divider ────────────────── */
.section-label {
    font-size: 0.72rem;
    letter-spacing: .12em;
    text-transform: uppercase;
    color: #5c6478;
    margin: 20px 0 8px;
    border-bottom: 1px solid #2a2f3e;
    padding-bottom: 4px;
}
</style>
""", unsafe_allow_html=True)

@st.cache_resource(show_spinner="🧠 Training model — won't happen again after this…")
def load_and_train_model():
    data = pd.read_csv("job_salary_prediction_dataset.csv")

    X = data.drop("salary", axis=1)
    y = data["salary"]

    categorical_features = [
        "job_title", "education_level", "industry",
        "company_size", "location", "remote_work",
    ]

    preprocessor = ColumnTransformer(
        transformers=[("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features)],
        remainder="passthrough",
    )

    model = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("regressor", GradientBoostingRegressor(
            n_estimators=200,
            max_depth=5,
            learning_rate=0.08,
            subsample=0.85,
            random_state=42,
        )),
    ])

    model.fit(X, y)

    y_pred_train = model.predict(X)
    train_r2  = r2_score(y, y_pred_train)
    train_mae = mean_absolute_error(y, y_pred_train)

    cv_scores = cross_val_score(model, X, y, cv=5, scoring="r2", n_jobs=-1)

    metrics = {
        "train_r2":   train_r2,
        "train_mae":  train_mae,
        "cv_r2_mean": cv_scores.mean(),
        "cv_r2_std":  cv_scores.std(),
    }

    return model, data, metrics

model, data, metrics = load_and_train_model()

with st.sidebar:
    st.markdown("## ⚙️ Employee Profile")
    st.markdown("---")

    st.markdown('<div class="section-label">Core Experience</div>', unsafe_allow_html=True)
    job_title        = st.selectbox("Job Title", sorted(data["job_title"].unique()))
    experience_years = st.slider("Years of Experience",
                                 int(data["experience_years"].min()),
                                 int(data["experience_years"].max()), 5)
    education_level  = st.selectbox("Education Level", sorted(data["education_level"].unique()))

    st.markdown('<div class="section-label">Skills & Certifications</div>', unsafe_allow_html=True)
    skills_count   = st.slider("Tech Skills",
                                int(data["skills_count"].min()),
                                int(data["skills_count"].max()), 5)
    certifications = st.slider("Certifications",
                                int(data["certifications"].min()),
                                int(data["certifications"].max()), 1)
    industry       = st.selectbox("Industry", sorted(data["industry"].unique()))

    st.markdown('<div class="section-label">Company Details</div>', unsafe_allow_html=True)
    company_size = st.selectbox("Company Size", sorted(data["company_size"].unique()))
    location     = st.selectbox("Location / Region", sorted(data["location"].unique()))
    remote_work  = st.selectbox("Remote Work?", sorted(data["remote_work"].unique()))

    st.markdown("---")
    predict_clicked = st.button("Predict Salary →", use_container_width=True)

st.title("📈 Tech Salary Predictor")
st.caption("GradientBoosting ML · configure the profile in the sidebar, then hit **Predict Salary**.")

tab1, tab2, tab3 = st.tabs(["🔮 Prediction", "📊 Analytics", "🧪 Model Performance"])

with tab1:
    if predict_clicked:
        input_data = pd.DataFrame({
            "job_title":        [job_title],
            "experience_years": [experience_years],
            "education_level":  [education_level],
            "skills_count":     [skills_count],
            "industry":         [industry],
            "company_size":     [company_size],
            "location":         [location],
            "remote_work":      [remote_work],
            "certifications":   [certifications],
        })

        prediction = model.predict(input_data)[0]
        mae  = metrics["train_mae"]
        low  = max(0, prediction - mae)
        high = prediction + mae

        st.markdown(f"""
        <div class="prediction-box">
            <div class="label">Estimated Base Salary</div>
            <div class="salary">${prediction:,.0f}</div>
            <div class="sub">Likely range &nbsp;·&nbsp; ${low:,.0f} – ${high:,.0f}</div>
        </div>
        """, unsafe_allow_html=True)

        c1, c2, c3 = st.columns(3)
        avg_role = data[data["job_title"] == job_title]["salary"].mean()
        avg_loc  = data[data["location"]  == location ]["salary"].mean()
        pct_rank = (data["salary"] < prediction).mean() * 100

        with c1:
            st.markdown(f"""<div class="metric-card">
                <h3>Avg for {job_title}</h3>
                <div class="value">${avg_role:,.0f}</div>
            </div>""", unsafe_allow_html=True)
        with c2:
            st.markdown(f"""<div class="metric-card">
                <h3>Avg in {location}</h3>
                <div class="value">${avg_loc:,.0f}</div>
            </div>""", unsafe_allow_html=True)
        with c3:
            st.markdown(f"""<div class="metric-card">
                <h3>Percentile</h3>
                <div class="value">{pct_rank:.0f}th</div>
            </div>""", unsafe_allow_html=True)

    else:
        st.info("👈 Configure the profile in the sidebar and click **Predict Salary** to see results.")

with tab2:
    st.subheader("Exploratory Data Analysis")
    
    layout_cfg = dict(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")

    c1, c2 = st.columns(2)
    with c1:
        fig1 = px.scatter(data, x="experience_years", y="salary", color="company_size",
                          title="Experience vs Salary by Company Size", opacity=0.65, template="plotly_dark")
        fig1.update_layout(**layout_cfg)
        st.plotly_chart(fig1, use_container_width=True)
        
    with c2:
        fig2 = px.box(data, x="job_title", y="salary", color="job_title",
                      title="Salary Ranges by Role", template="plotly_dark")
        fig2.update_layout(**layout_cfg)
        st.plotly_chart(fig2, use_container_width=True)

    c3, c4 = st.columns(2)
    with c3:
        cert_avg = data.groupby("certifications")["salary"].mean().reset_index()
        fig3 = px.bar(cert_avg, x="certifications", y="salary", color="certifications",
                      title="Avg Salary by Number of Certifications", template="plotly_dark")
        fig3.update_layout(**layout_cfg)
        st.plotly_chart(fig3, use_container_width=True)
        
    with c4:
        remote_avg = data.groupby("remote_work")["salary"].mean().reset_index()
        fig4 = px.pie(remote_avg, names="remote_work", values="salary", hole=0.4,
                      title="Avg Salary Share: Remote vs On-Site", template="plotly_dark")
        fig4.update_layout(**layout_cfg)
        st.plotly_chart(fig4, use_container_width=True)

with tab3:
    st.subheader("Model Accuracy Metrics")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Training R²",  f"{metrics['train_r2']:.4f}")
    m2.metric("Training MAE", f"${metrics['train_mae']:,.0f}")
    m3.metric("CV R² (mean)", f"{metrics['cv_r2_mean']:.4f}")
    m4.metric("CV R² (±std)", f"{metrics['cv_r2_std']:.4f}")

    st.caption(
        "**R²** measures how much variance the model explains (1.0 = perfect). "
        "**MAE** is the average absolute dollar error. "
        "**CV R²** is the 5-fold cross-validated score — most honest accuracy estimate."
    )

    st.markdown("#### Predicted vs Actual (training set)")
    X_all     = data.drop("salary", axis=1)
    y_all     = data["salary"]
    y_pred    = model.predict(X_all)
    residuals = y_all - y_pred

    fig_res = go.Figure()
    fig_res.add_trace(go.Scatter(
        x=y_pred, y=residuals,
        mode="markers",
        marker=dict(color="#3d5afe", opacity=0.4, size=4),
        name="Residual",
    ))
    fig_res.add_hline(y=0, line_dash="dash", line_color="#ef5350")
    fig_res.update_layout(
        xaxis_title="Predicted Salary ($)",
        yaxis_title="Residual ($)",
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=350,
    )
    st.plotly_chart(fig_res, use_container_width=True)

    fig_actual = px.scatter(x=y_all, y=y_pred, labels={"x": "Actual Salary ($)", "y": "Predicted Salary ($)"})
    fig_actual.add_trace(go.Scatter(x=[y_all.min(), y_all.max()], y=[y_all.min(), y_all.max()], 
                                     mode='lines', line=dict(color='red', dash='dash'), name='Perfect Prediction'))
    fig_actual.update_layout(title="Actual vs Predicted Salary", template="plotly_dark")
    st.plotly_chart(fig_actual, use_container_width=True)