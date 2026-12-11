"""Streamlit web application for PS 01: Fraudulent Job & Internship Detector."""

from __future__ import annotations

import json
from pathlib import Path

import streamlit as st

from src.predict import load_model, predict_posting
from src.train import train_model

MODEL_PATH = Path("models/job_scam_model.joblib")
METRICS_PATH = Path("models/metrics.json")

PRESETS = {
    "Select an example posting...": {
        "role_title": "",
        "company_name": "",
        "salary_info": "",
        "recruiter_contact": "",
        "application_notes": "",
        "description": "",
    },
    "Suspicious: Upfront Fee + Telegram": {
        "role_title": "Remote Data Entry & Chat Intern",
        "company_name": "Global FastHire Solutions",
        "salary_info": "INR 75,000 / month (No experience needed)",
        "recruiter_contact": "hr.fasthire2026@gmail.com | Telegram: @hr_recruiter_vip",
        "application_notes": "Pay refundable onboarding fee of INR 1,500 to receive offer letter today.",
        "description": "URGENT HIRING!! Work from home 2 hours daily with zero skills required. Guaranteed high income and instant offer letter. Limited seats left!",
    },
    "Legitimate: Structured Software Internship": {
        "role_title": "Backend Engineering Intern",
        "company_name": "Kaveri Cloud Technologies",
        "salary_info": "INR 18,000 / month stipend (6 months)",
        "recruiter_contact": "careers@kavericloud.example.com",
        "application_notes": "Apply via official careers portal; includes coding assessment and technical interview.",
        "description": "Collaborate with backend engineers to build REST APIs in Python, write unit tests, and review pull requests. Ideal for students familiar with Git and SQL.",
    },
}

st.set_page_config(
    page_title="JobGuard AI — Fraudulent Job & Internship Detector",
    page_icon="🛡️",
    layout="wide",
)

st.title("🛡️ JobGuard AI — Fraudulent Job & Internship Detector")
st.caption("AI BuildFest 2026 • Track 01: AI for Trust & Security (PS 01)")

with st.sidebar:
    st.header("Model Status & Training")
    if not MODEL_PATH.exists():
        st.warning("Model not trained yet.")
    if st.button("Train / Retrain Model", use_container_width=True):
        with st.spinner("Training TF-IDF + Logistic Regression model..."):
            metrics = train_model()
        st.success("Model trained and saved!")
        st.rerun()

    if METRICS_PATH.exists():
        metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
        st.metric("Training Samples", metrics.get("num_samples", "-"))
        st.metric("Test Accuracy", f"{metrics.get('test_accuracy', 0) * 100:.1f}%")
        if metrics.get("cv_f1_mean") is not None:
            st.metric("CV F1 Score", f"{metrics.get('cv_f1_mean', 0):.2f}")

preset_choice = st.selectbox("Load a sample posting", list(PRESETS.keys()))
preset = PRESETS[preset_choice]

col1, col2 = st.columns(2)
with col1:
    role_title = st.text_input("Job / Internship Title", value=preset["role_title"])
    company_name = st.text_input("Company Name", value=preset["company_name"])
    salary_info = st.text_input("Salary / Stipend Claim", value=preset["salary_info"])
with col2:
    recruiter_contact = st.text_input("Recruiter Email / Contact Channel", value=preset["recruiter_contact"])
    application_notes = st.text_input("Application / Onboarding Requirements", value=preset["application_notes"])

description = st.text_area(
    "Job / Internship Description",
    value=preset["description"],
    height=180,
    placeholder="Paste the job or internship description here...",
)

if st.button("Analyze Opportunity", type="primary"):
    if not any([role_title.strip(), description.strip(), application_notes.strip(), salary_info.strip()]):
        st.error("Please enter at least a role title, description, salary info, or application notes.")
    else:
        try:
            model = load_model(MODEL_PATH)
        except FileNotFoundError:
            with st.spinner("Training initial model..."):
                train_model()
            model = load_model(MODEL_PATH)

        result = predict_posting(
            description=description,
            role_title=role_title,
            company_name=company_name,
            recruiter_contact=recruiter_contact,
            salary_info=salary_info,
            application_notes=application_notes,
            model=model,
        )

        st.divider()
        m1, m2, m3 = st.columns(3)
        m1.metric("Risk Score", f"{result.risk_score} / 100")
        m2.metric("Risk Level", result.risk_level)
        m3.metric("ML Scam Probability", f"{result.ml_probability * 100:.1f}%")

        if result.risk_level == "High Risk":
            st.error(f"**{result.risk_level}** — Proceed with extreme caution.")
        elif result.risk_level == "Medium Risk":
            st.warning(f"**{result.risk_level}** — Verify company and recruiter details carefully.")
        else:
            st.success(f"**{result.risk_level}** — Posting appears relatively standard.")

        st.subheader("Why This Assessment Was Made")
        for item in result.explanations:
            st.write(f"- {item}")
