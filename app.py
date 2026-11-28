"""
CrediNaija Credit Intelligence
Streamlit front end for CrediNaija with adjustable classification threshold and builder attribution.

Expected model artifacts (either location is supported):
    ./credinaija_lr_pipeline.joblib
    ./credinaija_regression_model.joblib
    ./models/<artifact>.joblib

Run:
    pip install -r requirements.txt
    streamlit run app.py

Important:
- The model was trained on synthetic data and is for demonstration/portfolio use only.
- The notebook trains the Logistic Regression pipeline to predict `creditworthy` (1 = yes).
- Do not use this demo to make real lending decisions.
"""

from pathlib import Path
import warnings

import joblib
import numpy as np
import pandas as pd
import streamlit as st

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------
# Page configuration and theme
# ---------------------------------------------------------------------
st.set_page_config(
    page_title="CrediNaija | Credit Intelligence",
    page_icon="🇳🇬",
    layout="wide",
    initial_sidebar_state="expanded",
)

ROOT = Path(__file__).resolve().parent

# Support both the repository-root layout and a dedicated models/ folder.
CLASSIFIER_MODEL_CANDIDATES = [
    ROOT / "credinaija_lr_pipeline.joblib",
    ROOT / "models" / "credinaija_lr_pipeline.joblib",
]
REGRESSION_MODEL_CANDIDATES = [
    ROOT / "credinaija_regression_model.joblib",
    ROOT / "models" / "credinaija_regression_model.joblib",
]

NAVY = "#071321"
NAVY_2 = "#142A40"
TEAL = "#19D3C5"
MINT = "#153B3B"
INK = "#F1F6FC"
MUTED = "#B5C4D3"
BG = "#091421"
WHITE = "#14263A"
AMBER = "#FFC857"
RED = "#FF7777"

st.markdown(
    f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');
    html, body, [class*="css"] {{ font-family: 'DM Sans', sans-serif; }}
    .stApp {{ background: {BG}; color: {INK}; }}
    [data-testid="stSidebar"] {{ background: {NAVY}; }}
    [data-testid="stSidebar"] * {{ color: #F5FAFC !important; }}
    [data-testid="stSidebar"] .stRadio label {{ color: #E5F0F5 !important; }}
    .block-container {{ padding-top: 1.5rem; padding-bottom: 2.5rem; max-width: 1440px; }}
    .hero {{
        background: linear-gradient(110deg, rgba(16,36,58,.98) 0%, rgba(23,54,81,.92) 58%, rgba(19,184,166,.78) 100%),
                    url('https://images.unsplash.com/photo-1563013544-824ae1b704d3?auto=format&fit=crop&w=1800&q=85');
        background-size: cover; background-position: center;
        border-radius: 22px; padding: 34px 38px; color: white;
        min-height: 220px; box-shadow: 0 12px 34px rgba(16,36,58,.14);
    }}
    .hero h1 {{ color: white; font-size: 2.25rem; font-weight: 800; margin: 0 0 8px 0; }}
    .hero p {{ color: #D7E8EF; font-size: 1rem; max-width: 680px; margin: 0; }}
    .eyebrow {{ color: #8CE6D9; font-size: .75rem; font-weight: 800; letter-spacing: .15em; text-transform: uppercase; }}
    .metric-card {{
        background: {WHITE}; border: 1px solid #E5EBF0; border-radius: 16px;
        padding: 18px 20px; box-shadow: 0 4px 16px rgba(20,45,65,.04);
        min-height: 112px;
    }}
    .metric-label {{ color: {MUTED}; font-size: .82rem; font-weight: 600; }}
    .metric-value {{ color: {NAVY}; font-size: 1.65rem; font-weight: 800; margin-top: 5px; }}
    .metric-note {{ color: {MUTED}; font-size: .76rem; margin-top: 3px; }}
    .section-title {{ color: {NAVY}; font-size: 1.18rem; font-weight: 800; margin: 8px 0 12px 0; }}
    .subtle {{ color: {MUTED}; font-size: .88rem; }}
    .result-card {{
        border-radius: 18px; padding: 24px; background: white;
        border: 1px solid #E5EBF0; box-shadow: 0 8px 24px rgba(20,45,65,.06);
    }}
    .score {{ font-size: 3rem; line-height: 1.1; font-weight: 800; color: {NAVY}; }}
    .pill {{ display:inline-block; padding:6px 12px; border-radius:30px; font-weight:700; font-size:.78rem; }}
    .good {{ background:#DDF7EA; color:#147A4B; }}
    .watch {{ background:#FFF2D7; color:#946200; }}
    .risk {{ background:#FCE5E5; color:#A93232; }}
    div.stButton > button, div.stFormSubmitButton > button {{
        background: {TEAL}; color: white; border: 0; border-radius: 10px;
        padding: .65rem 1.2rem; font-weight: 700; min-height: 44px;
    }}
    div.stButton > button:hover, div.stFormSubmitButton > button:hover {{
        background: #0E9F91; color: white; border: 0;
    }}
    div[data-testid="stForm"] {{
        background: white; padding: 22px; border: 1px solid #E5EBF0;
        border-radius: 18px; box-shadow: 0 4px 18px rgba(20,45,65,.04);
    }}
    .footer {{ color: #8291A0; font-size: .75rem; text-align:center; padding: 22px 0 4px; }}

    /* High-contrast dark fintech interface */
    .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {{
        background: {BG} !important; color: {INK} !important;
    }}
    [data-testid="stHeader"] {{ background: rgba(9,20,33,.96) !important; }}
    [data-testid="stSidebar"] {{ background: #06101D !important; border-right: 1px solid #263B50; }}
    [data-testid="stSidebar"] * {{ color: #EAF2FA !important; }}
    .metric-card, .result-card, div[data-testid="stForm"] {{
        background: #14263A !important; color: #F1F6FC !important;
        border: 1px solid #2B435B !important;
        box-shadow: 0 8px 24px rgba(0,0,0,.22) !important;
    }}
    .metric-label, .metric-note, .subtle, .stCaption, small {{
        color: #B9C9D8 !important;
    }}
    .metric-value, .score, .section-title,
    [data-testid="stMetricValue"], [data-testid="stMetricLabel"] {{
        color: #F5FAFF !important;
    }}
    h1, h2, h3, h4, p, label, .stMarkdown, [data-testid="stWidgetLabel"] {{
        color: #EDF4FB;
    }}
    .stTextInput input, .stNumberInput input, .stTextArea textarea,
    [data-baseweb="select"] > div, [data-baseweb="input"] > div,
    [data-baseweb="textarea"] > div {{
        background: #1B3047 !important; color: #FFFFFF !important;
        border: 1px solid #49627A !important; border-radius: 9px !important;
        -webkit-text-fill-color: #FFFFFF !important;
    }}
    [data-baseweb="select"] span, [data-baseweb="select"] div,
    [data-baseweb="popover"], [role="listbox"], [role="option"] {{
        color: #F5FAFF !important;
    }}
    [data-baseweb="popover"], [role="listbox"] {{
        background: #172B40 !important; border: 1px solid #49627A !important;
    }}
    [role="option"]:hover {{ background: #25445F !important; }}
    input, textarea {{ caret-color: #19D3C5 !important; }}
    [data-testid="stAlert"] {{
        background: #182C41 !important; color: #F5FAFF !important;
        border: 1px solid #38536D !important;
    }}
    [data-testid="stDataFrame"], [data-testid="stTable"] {{
        background: #14263A !important;
    }}
    .stProgress > div > div {{ background: #19D3C5 !important; }}
    div.stButton > button, div.stFormSubmitButton > button,
    [data-testid="stDownloadButton"] button {{
        background: #19BFAF !important; color: #061521 !important;
        font-weight: 800 !important; border: 1px solid #40E0D0 !important;
    }}
    div.stButton > button:hover, div.stFormSubmitButton > button:hover,
    [data-testid="stDownloadButton"] button:hover {{
        background: #43E2D3 !important; color: #061521 !important;
    }}
    .good {{ background:#174B3A !important; color:#9AF0C5 !important; }}
    .watch {{ background:#51401C !important; color:#FFD98A !important; }}
    .risk {{ background:#512B32 !important; color:#FFB4B4 !important; }}
    hr {{ border-color: #2A4056 !important; }}
    .footer {{ color: #9FB1C2 !important; }}

    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------
# Exact input schema used by the notebook (target and leakage fields omitted)
# ---------------------------------------------------------------------
FEATURES = [
    "customer_age",
    "state",
    "geopolitical_zone",
    "residential_area_type",
    "education_level",
    "employment_type",
    "employment_years",
    "monthly_net_income_ngn",
    "other_monthly_income_ngn",
    "monthly_living_expenses_ngn",
    "existing_monthly_debt_repayment_ngn",
    "debt_to_income_ratio",
    "banking_relationship_years",
    "bank_account_age_months",
    "average_monthly_transactions",
    "average_monthly_balance_ngn",
    "mobile_money_usage",
    "digital_repayment_history",
    "number_of_previous_loans",
    "late_payments_last_12m",
    "missed_payments_last_12m",
    "previous_default_flag",
    "credit_utilization_ratio",
    "bureau_score",
    "credit_history_months",
    "loan_amount_requested_ngn",
    "loan_term_months",
    "annual_interest_rate_percent",
    "loan_purpose",
    "collateral_type",
    "guarantor_available",
    "loan_to_annual_income_ratio",
]

# Linear Regression predicts bureau_score from the remaining applicant predictors.
REGRESSION_FEATURES = [feature for feature in FEATURES if feature != "bureau_score"]

CATEGORIES = {
    "state": [
        "Lagos", "Oyo", "Ogun", "FCT", "Rivers", "Kano", "Kaduna", "Enugu",
        "Anambra", "Delta", "Edo", "Abia", "Imo", "Akwa Ibom", "Cross River",
        "Plateau", "Nasarawa", "Kwara", "Osun", "Ondo", "Ekiti", "Benue",
        "Niger", "Borno", "Sokoto", "Katsina", "Jigawa", "Bauchi", "Gombe",
        "Yobe", "Adamawa", "Taraba", "Kebbi", "Zamfara", "Ebonyi", "Bayelsa",
    ],
    "geopolitical_zone": [
        "North Central", "North East", "North West", "South East", "South South", "South West"
    ],
    "residential_area_type": ["Urban", "Peri-urban", "Rural"],
    "education_level": ["Primary", "Secondary", "OND/NCE", "HND/Bachelor", "Postgraduate"],
    "employment_type": [
        "Salaried - Private", "Salaried - Public", "Self-employed",
        "Trader/Merchant", "Gig/Contract", "Unemployed"
    ],
    "mobile_money_usage": ["Low", "Medium", "High"],
    "digital_repayment_history": ["No history", "Good", "Mixed", "Poor"],
    "loan_purpose": [
        "Business working capital", "Emergency expense", "Education", "Medical",
        "Household needs", "Rent", "Asset purchase", "Debt consolidation"
    ],
    "collateral_type": ["None", "Vehicle", "Property", "Salary domiciliation", "Other"],
    "guarantor_available": ["No", "Yes"],
}

STATE_ZONE = {
    "Lagos":"South West","Oyo":"South West","Ogun":"South West","Osun":"South West",
    "Ondo":"South West","Ekiti":"South West","FCT":"North Central","Kwara":"North Central",
    "Plateau":"North Central","Nasarawa":"North Central","Benue":"North Central","Niger":"North Central",
    "Rivers":"South South","Delta":"South South","Edo":"South South","Akwa Ibom":"South South",
    "Cross River":"South South","Bayelsa":"South South","Enugu":"South East","Anambra":"South East",
    "Abia":"South East","Imo":"South East","Ebonyi":"South East","Kano":"North West",
    "Kaduna":"North West","Sokoto":"North West","Katsina":"North West","Jigawa":"North West",
    "Kebbi":"North West","Zamfara":"North West","Bauchi":"North East","Gombe":"North East",
    "Borno":"North East","Yobe":"North East","Adamawa":"North East","Taraba":"North East"
}

def load_artifact(candidates, artifact_label):
    model_path = next((path for path in candidates if path.is_file()), None)
    if model_path is None:
        checked = "\\n".join(f"- `{path}`" for path in candidates)
        return None, (
            f"{artifact_label} file not found. Upload the expected `.joblib` file "
            f"beside `app.py` or inside `models/`. Checked locations:\\n{checked}"
        )
    try:
        return joblib.load(model_path), None
    except Exception as exc:
        return None, (
            f"Found {artifact_label} at `{model_path}`, but it could not be loaded. "
            f"Check scikit-learn version compatibility. Details: {exc}"
        )


classifier_model, classifier_error = load_artifact(
    CLASSIFIER_MODEL_CANDIDATES, "Creditworthiness classifier"
)
regression_model, regression_error = load_artifact(
    REGRESSION_MODEL_CANDIDATES, "Credit score regression model"
)

def naira(value):
    return f"₦{value:,.0f}"

def score_band(score):
    if score >= 750:
        return "Excellent", "good"
    if score >= 700:
        return "Very good", "good"
    if score >= 650:
        return "Good", "good"
    if score >= 600:
        return "Fair", "watch"
    if score >= 500:
        return "Poor", "risk"
    return "Very poor", "risk"

def get_class_one_probability(pipeline, frame):
    """Return probability for target class 1 regardless of estimator class ordering."""
    probabilities = pipeline.predict_proba(frame)
    classes = list(pipeline.classes_)
    if 1 not in classes:
        raise ValueError("The fitted model does not contain target class 1.")
    return float(probabilities[0, classes.index(1)])

# ---------------------------------------------------------------------
# Sidebar navigation
# ---------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        f"""
        <div style="padding:10px 4px 24px 4px;">
            <div style="display:flex;align-items:center;gap:11px;">
                <div style="background:{TEAL};width:44px;height:44px;border-radius:13px;
                            display:flex;align-items:center;justify-content:center;font-size:24px;">
                    🏦
                </div>
                <div>
                    <div style="font-size:1.28rem;font-weight:800;line-height:1.1;">CrediNaija</div>
                    <div style="font-size:.65rem;letter-spacing:.13em;color:#8CE6D9;">CREDIT INTELLIGENCE</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    page = st.radio(
        "WORKSPACE",
        ["Overview", "Assess an applicant", "About the model"],
        label_visibility="visible",
    )
    st.markdown("---")
    st.markdown("**🎚️ MODEL DECISION THRESHOLD**")
    decision_threshold = st.slider(
        "Creditworthy probability cut-off",
        min_value=0.10,
        max_value=0.90,
        value=0.50,
        step=0.01,
        format="%.2f",
        help=(
            "An applicant is classified as creditworthy when the model probability "
            "for class 1 is greater than or equal to this threshold. Lower thresholds "
            "classify more applicants as creditworthy; higher thresholds are stricter."
        ),
        key="creditworthy_threshold",
    )
    st.caption(f"Current cut-off: {decision_threshold:.0%} probability for class 1")
    st.markdown("---")
    st.markdown("**🛡️ Secure assessment workspace**")
    st.caption("Demo interface • Synthetic training data")
    st.markdown("---")
    st.caption("A Waterside Tree Limited collaboration")
    st.caption("Built by Tolulope Emuleomo")
    st.caption("Naija Data Professor")
    st.markdown("---")
    st.markdown("**CONNECT WITH THE BUILDER**")
    st.markdown(
        "[LinkedIn](https://www.linkedin.com/in/tolulope-emuleomo-77a231270/)  ·  "
        "[X](https://x.com/naijadataprof)  ·  "
        "[Medium](https://medium.com/@dataprofessor_)"
    )
    st.caption("✉️ dataprofessor290@gmail.com")
    st.caption("🌐 watersidetree.com")

# ---------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------
st.markdown(
    """
    <div class="hero">
      <div class="eyebrow">NIGERIA • CREDIT RISK • DECISION INTELLIGENCE</div>
      <h1>Make every lending decision count.</h1>
      <p>Assess applicant creditworthiness with a consistent, data-driven view of
      income, repayment behaviour, existing obligations and loan affordability.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

if classifier_error:
    st.warning(classifier_error)
if regression_error:
    st.warning(regression_error)

if page == "Overview":
    st.markdown('<div class="section-title">Your credit intelligence workspace</div>', unsafe_allow_html=True)
    st.markdown(
        '<p class="subtle">A decision-support interface for reviewing a customer profile and '
        'estimating the likelihood of meeting repayment obligations.</p>',
        unsafe_allow_html=True,
    )
    a, b, c, d = st.columns(4)
    cards = [
        (a, "🎯", "Credit score", "300–850", "Illustrative score scale"),
        (b, "🧠", "Risk prediction", "AI-assisted", "Logistic Regression pipeline"),
        (c, "📊", "Input dimensions", "32", "Applicant and loan attributes"),
        (d, "🇳🇬", "Market context", "Nigeria", "NGN-denominated assessment"),
    ]
    for col, icon, label, value, note in cards:
        with col:
            st.markdown(
                f'<div class="metric-card"><div class="metric-label">{icon} &nbsp;{label}</div>'
                f'<div class="metric-value">{value}</div><div class="metric-note">{note}</div></div>',
                unsafe_allow_html=True,
            )
    st.markdown("")
    left, right = st.columns([1.2, 0.8], gap="large")
    with left:
        st.markdown('<div class="section-title">A clearer view of borrower risk</div>', unsafe_allow_html=True)
        st.markdown(
            """
            <div class="metric-card" style="min-height:220px;">
              <h3 style="color:#10243A;margin-top:0;">Built around the lending journey</h3>
              <p class="subtle">Review customer affordability, understand repayment history,
              estimate creditworthiness and support a consistent credit review process.</p>
              <div style="display:flex;gap:12px;flex-wrap:wrap;margin-top:18px;">
                <span class="pill good">✓ Applicant profile</span>
                <span class="pill good">✓ Affordability signals</span>
                <span class="pill watch">◷ Risk review</span>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with right:
        st.markdown('<div class="section-title">Quick start</div>', unsafe_allow_html=True)
        st.info("Open **Assess an applicant** to enter a sample applicant profile and generate a prediction.")
        st.caption("The model artifact must be placed in `models/credinaija_lr_pipeline.joblib`.")
        if st.button("Go to applicant assessment", use_container_width=True):
            st.session_state["page_jump"] = True
            st.rerun()

    st.markdown('<div class="section-title">Responsible use</div>', unsafe_allow_html=True)
    st.warning(
        "This is a portfolio demonstration trained on synthetic data. Its predictions and "
        "illustrative score bands are not validated for live credit decisions. Do not use "
        "the output as the sole basis for approving, pricing or declining a loan."
    )

elif page == "Assess an applicant":
    st.markdown('<div class="section-title">New applicant assessment</div>', unsafe_allow_html=True)
    st.markdown(
        '<p class="subtle">Enter the applicant and requested loan details. '
        'Fields are aligned to the feature schema used in the notebook.</p>',
        unsafe_allow_html=True,
    )

    with st.form("applicant_form", clear_on_submit=False):
        st.markdown("#### 👤 Applicant profile")
        p1, p2, p3 = st.columns(3)
        with p1:
            age = st.number_input("Age (years)", 18, 100, 34)
            state = st.selectbox("State of residence", CATEGORIES["state"], index=0)
            area = st.selectbox("Residential area", CATEGORIES["residential_area_type"])
            education = st.selectbox("Education level", CATEGORIES["education_level"], index=3)
        with p2:
            employment = st.selectbox("Employment type", CATEGORIES["employment_type"], index=0)
            employment_years = st.number_input("Years in employment/business", 0.0, 50.0, 4.0, 0.5)
            bank_years = st.number_input("Banking relationship (years)", 0, 50, 5)
            account_months = st.number_input("Bank account age (months)", 1, 600, 48)
        with p3:
            mobile = st.selectbox("Mobile money usage", CATEGORIES["mobile_money_usage"], index=1)
            digital_history = st.selectbox("Digital repayment history", CATEGORIES["digital_repayment_history"], index=0)
            previous_loans = st.number_input("Previous loans", 0, 100, 2)
            st.info("CrediNaija will estimate the applicant’s bureau-style credit score using Linear Regression.")

        st.markdown("---")
        st.markdown("#### 💳 Income, expenses and banking activity")
        f1, f2, f3 = st.columns(3)
        with f1:
            income = st.number_input("Monthly net income (₦)", 15000, 100000000, 250000, 5000, format="%d")
            other_income = st.number_input("Other monthly income (₦)", 0, 50000000, 20000, 5000, format="%d")
            expenses = st.number_input("Monthly living expenses (₦)", 0, 100000000, 130000, 5000, format="%d")
        with f2:
            existing_debt = st.number_input("Existing monthly debt repayment (₦)", 0, 100000000, 30000, 5000, format="%d")
            avg_balance = st.number_input("Average monthly account balance (₦)", 0, 100000000, 180000, 5000, format="%d")
            transactions = st.number_input("Average monthly transactions", 0, 10000, 35)
        with f3:
            late_payments = st.number_input("Late payments in last 12 months", 0, 100, 0)
            missed_payments = st.number_input("Missed payments in last 12 months", 0, 100, 0)
            previous_default = st.selectbox("Previous default recorded?", [0, 1], format_func=lambda x: "No" if x == 0 else "Yes")
            credit_util = st.slider("Credit utilisation ratio", 0.0, 1.0, 0.25, 0.01)
            credit_history = st.number_input("Credit history (months)", 0, 600, 36)

        st.markdown("---")
        st.markdown("#### 🏦 Loan request")
        l1, l2, l3 = st.columns(3)
        with l1:
            loan_amount = st.number_input("Loan amount requested (₦)", 20000, 100000000, 500000, 5000, format="%d")
            loan_term = st.selectbox("Loan term (months)", [1, 3, 6, 9, 12, 18, 24, 36], index=4)
        with l2:
            interest_rate = st.number_input("Annual interest rate (%)", 0.0, 100.0, 29.0, 0.5)
            purpose = st.selectbox("Loan purpose", CATEGORIES["loan_purpose"], index=0)
        with l3:
            collateral = st.selectbox("Collateral type", CATEGORIES["collateral_type"])
            guarantor = st.selectbox("Guarantor available?", CATEGORIES["guarantor_available"])

        submitted = st.form_submit_button("⚡ Generate credit assessment", use_container_width=True)

    if submitted:
        if regression_model is None:
            st.error(
                regression_error
                or "The Linear Regression model is unavailable. Check credinaija_regression_model.joblib."
            )
        elif classifier_model is None:
            st.error(
                classifier_error
                or "The Logistic Regression classifier is unavailable. Check credinaija_lr_pipeline.joblib."
            )
        elif income <= 0:
            st.error("Monthly net income must be greater than zero.")
        elif expenses > income + other_income:
            st.error("Please review the income and expense values: monthly expenses exceed declared total income.")
        else:
            total_income = income + other_income
            zone = STATE_ZONE.get(state, "South West")
            row = {
                "customer_age": int(age),
                "state": state,
                "geopolitical_zone": zone,
                "residential_area_type": area,
                "education_level": education,
                "employment_type": employment,
                "employment_years": float(employment_years),
                "monthly_net_income_ngn": int(income),
                "other_monthly_income_ngn": int(other_income),
                "monthly_living_expenses_ngn": int(expenses),
                "existing_monthly_debt_repayment_ngn": int(existing_debt),
                "debt_to_income_ratio": round(existing_debt / income, 3),
                "banking_relationship_years": int(bank_years),
                "bank_account_age_months": int(account_months),
                "average_monthly_transactions": int(transactions),
                "average_monthly_balance_ngn": int(avg_balance),
                "mobile_money_usage": mobile,
                "digital_repayment_history": digital_history,
                "number_of_previous_loans": int(previous_loans),
                "late_payments_last_12m": int(late_payments),
                "missed_payments_last_12m": int(missed_payments),
                "previous_default_flag": int(previous_default),
                "credit_utilization_ratio": float(credit_util),
                "credit_history_months": int(credit_history),
                "loan_amount_requested_ngn": int(loan_amount),
                "loan_term_months": int(loan_term),
                "annual_interest_rate_percent": float(interest_rate),
                "loan_purpose": purpose,
                "collateral_type": collateral,
                "guarantor_available": guarantor,
                "loan_to_annual_income_ratio": round(loan_amount / (total_income * 12), 3),
            }

            try:
                if regression_model is None:
                    raise RuntimeError(
                        "Linear Regression model is missing. Upload "
                        "credinaija_regression_model.joblib beside app.py or inside models/."
                    )
                if classifier_model is None:
                    raise RuntimeError(
                        "Creditworthiness classifier is missing. Upload "
                        "credinaija_lr_pipeline.joblib beside app.py or inside models/."
                    )

                # Stage 1: estimate bureau_score using the Linear Regression pipeline.
                regression_input = pd.DataFrame(
                    [{feature: row[feature] for feature in REGRESSION_FEATURES}],
                    columns=REGRESSION_FEATURES,
                )
                raw_score = float(regression_model.predict(regression_input)[0])
                predicted_bureau_score = int(np.clip(round(raw_score), 300, 850))

                # Stage 2: use the estimated bureau_score in the creditworthiness classifier.
                row["bureau_score"] = predicted_bureau_score
                applicant = pd.DataFrame([row], columns=FEATURES)

                p_creditworthy = get_class_one_probability(classifier_model, applicant)
                p_default = 1.0 - p_creditworthy

                credit_score = predicted_bureau_score
                band, band_class = score_band(credit_score)

                st.session_state["last_assessment"] = {
                    "credit_score": credit_score,
                    "raw_predicted_bureau_score": raw_score,
                    "band": band,
                    "band_class": band_class,
                    "p_creditworthy": p_creditworthy,
                    "p_default": p_default,
                    "row": row,
                }
            except Exception as exc:
                st.error(
                    "The model could not score this applicant. Check that the deployed model "
                    f"was trained with the exact feature schema shown in the notebook. Details: {exc}"
                )

    result = st.session_state.get("last_assessment")
    if result:
        st.markdown("---")
        st.markdown('<div class="section-title">Assessment result</div>', unsafe_allow_html=True)
        score_col, probability_col, status_col = st.columns([1, 1, 1.2])
        with score_col:
            st.markdown(
                f'<div class="result-card"><div class="metric-label">PREDICTED CREDIT SCORE · LINEAR REGRESSION</div>'
                f'<div class="score">{result["credit_score"]}</div>'
                f'<span class="pill {result["band_class"]}">{result["band"]}</span>'
                f'<p class="subtle" style="margin-top:12px;">Predicted bureau-style score, bounded to 300–850 for display</p></div>',
                unsafe_allow_html=True,
            )
        with probability_col:
            st.markdown(
                f'<div class="result-card"><div class="metric-label">MODEL ESTIMATE: CREDITWORTHY</div>'
                f'<div class="score">{result["p_creditworthy"]:.1%}</div>'
                f'<p class="subtle">Model probability for class 1</p></div>',
                unsafe_allow_html=True,
            )
        with status_col:
            is_creditworthy = result["p_creditworthy"] >= decision_threshold
            if is_creditworthy:
                decision_text, decision_class = "Predicted: Creditworthy", "good"
                explanation = (
                    f"The class-1 probability ({result['p_creditworthy']:.1%}) meets or "
                    f"exceeds your selected {decision_threshold:.0%} threshold."
                )
            else:
                decision_text, decision_class = "Predicted: Not creditworthy", "risk"
                explanation = (
                    f"The class-1 probability ({result['p_creditworthy']:.1%}) is below "
                    f"your selected {decision_threshold:.0%} threshold."
                )
            st.markdown(
                f'<div class="result-card"><div class="metric-label">MODEL CLASSIFICATION</div>'
                f'<h2 style="color:{NAVY};margin:12px 0;">{decision_text}</h2>'
                f'<span class="pill {decision_class}">Decision support only</span>'
                f'<p class="subtle" style="margin-top:12px;">{explanation}</p>'
                f'<p class="subtle">Adjust the threshold in the left sidebar to change this classification.</p></div>',
                unsafe_allow_html=True,
            )

        st.markdown("#### Applicant affordability snapshot")
        r = result["row"]
        net_after_expenses = r["monthly_net_income_ngn"] + r["other_monthly_income_ngn"] - r["monthly_living_expenses_ngn"]
        x1, x2, x3, x4 = st.columns(4)
        with x1:
            st.metric("Monthly income", naira(r["monthly_net_income_ngn"] + r["other_monthly_income_ngn"]))
        with x2:
            st.metric("Monthly expenses", naira(r["monthly_living_expenses_ngn"]))
        with x3:
            st.metric("Existing debt / income", f"{r['debt_to_income_ratio']:.1%}")
        with x4:
            st.metric("Income after expenses", naira(net_after_expenses))

        st.progress(float(np.clip(result["p_creditworthy"], 0, 1)))
        st.caption(
            "Probability shown is the fitted model's class probability. The notebook uses "
            "RandomUnderSampler before fitting, so this probability should not be interpreted "
            "as a calibrated real-world probability of repayment."
        )

        report = pd.DataFrame([{
            "predicted_bureau_score_linear_regression": result["credit_score"],
            "raw_regression_prediction_before_display_clipping": round(result["raw_predicted_bureau_score"], 2),
            "predicted_score_band_illustrative": result["band"],
            "model_probability_creditworthy": round(result["p_creditworthy"], 4),
            "decision_threshold": round(decision_threshold, 4),
            "predicted_class": int(result["p_creditworthy"] >= decision_threshold),
            "predicted_class_label": (
                "Creditworthy" if result["p_creditworthy"] >= decision_threshold
                else "Not creditworthy"
            ),
            "model_probability_default_proxy": round(result["p_default"], 4),
            **r,
        }])
        st.download_button(
            "⬇️ Download applicant assessment",
            data=report.to_csv(index=False).encode("utf-8"),
            file_name="credinaija_applicant_assessment.csv",
            mime="text/csv",
        )
        st.warning(
            "No automated approval or rejection is made. The score bands and decision-support "
            "labels are illustrative. Use human review, fair-lending controls and independently "
            "validated, representative data before any operational use."
        )

elif page == "About the model":
    st.markdown('<div class="section-title">Model information & governance</div>', unsafe_allow_html=True)
    st.markdown(
        """
        <div class="metric-card">
          <h3 style="color:#10243A;margin-top:0;">Two-stage credit intelligence models</h3>
          <p class="subtle"><b>Stage 1 — Linear Regression:</b> predicts <code>bureau_score</code>
          from applicant and loan predictors, excluding bureau_score itself.</p>
          <p class="subtle"><b>Stage 2 — Logistic Regression:</b> receives the predicted bureau score
          and remaining applicant features to estimate <code>creditworthy</code> probability
          (1 = creditworthy, 0 = not creditworthy).</p>
          <p class="subtle"><b>Regression test metrics from your notebook:</b> MAE 44.02,
          RMSE 55.30 and R² 0.350. This indicates substantial prediction error and requires
          further validation and improvement before any operational lending use.</p>
          <p class="subtle"><b>Training approach:</b> 70/30 train-test split, followed by
          RandomUnderSampler on the training partition only.</p>
          <p class="subtle"><b>Excluded columns:</b> <code>default_probability_simulated</code>,
          <code>default_within_12_months</code> and <code>creditworthy</code>.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("#### Decision threshold")
    st.info(
        "The decision threshold is adjustable from 10% to 90% in the left sidebar. "
        "The app compares the model's class-1 probability (creditworthy) with that "
        "cut-off. A higher threshold is stricter; a lower threshold is more permissive. "
        "Select the threshold using validation data and the relative costs of false "
        "approvals and false declines, not by choosing a number solely to improve accuracy."
    )

    st.markdown("#### Product ownership & collaboration")
    st.markdown(
        """
        **Application:** CrediNaija Credit Intelligence  
        **Builder:** Tolulope Emuleomo  
        **Professional brand:** Naija Data Professor  
        **Collaboration:** Waterside Tree Limited  
        **Website:** [watersidetree.com](https://watersidetree.com)  
        **Email:** dataprofessor290@gmail.com  

        **Connect:** [LinkedIn](https://www.linkedin.com/in/tolulope-emuleomo-77a231270/) ·
        [X](https://x.com/naijadataprof) ·
        [Medium](https://medium.com/@dataprofessor_)
        """
    )

    st.markdown("#### Model deployment checklist")
    checklist = [
        "Export the fitted Logistic Regression classifier as `credinaija_lr_pipeline.joblib`.",
        "Export the fitted Linear Regression pipeline as `credinaija_regression_model.joblib`.",
        "Confirm the regression model uses all applicant predictors except `bureau_score`.",
        "Keep the exact feature names and data types used during model training.",
        "Validate probability calibration on a representative, untouched sample.",
        "Assess false approvals and false declines at an agreed operating threshold.",
        "Test for disparate impact and document lawful, relevant feature use.",
        "Add authentication, access controls, audit logs and data-retention safeguards before production.",
    ]
    for item in checklist:
        st.markdown(f"- {item}")
    st.warning(
        "This notebook uses synthetic customer data. Model performance on synthetic data does not "
        "establish performance on real Nigerian borrowers. Do not deploy for live lending decisions "
        "without representative validation, governance, security and regulatory review."
    )

st.markdown(
    '<div class="footer">CrediNaija Credit Intelligence · Built by Tolulope Emuleomo '
    '(Naija Data Professor) in collaboration with Waterside Tree Limited · '
    '<a href="https://watersidetree.com" target="_blank">watersidetree.com</a> · '
    '<a href="mailto:dataprofessor290@gmail.com">Contact</a></div>',
    unsafe_allow_html=True,
)