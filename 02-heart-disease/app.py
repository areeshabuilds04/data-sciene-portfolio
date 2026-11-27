import pathlib
import joblib
import pandas as pd
import streamlit as st

# --- Page Config ---
st.set_page_config(
    page_title="CardioGuard | Heart Disease Risk Screening",
    page_icon="🫀",
    layout="centered",
)

# --- Aesthetic Soft Medical Styling ---
st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(135deg, #fff5f7 0%, #f8f9fc 100%);
        color: #1f2937;
    }
    .stApp h1, .stApp h2, .stApp h3, .stApp label, .stApp p {
        color: #1f2937 !important;
    }
    .hero-card {
        background: #ffffff;
        padding: 1.6rem 1.8rem;
        border-radius: 18px;
        border: 1px solid #f3d5dc;
        box-shadow: 0 6px 20px rgba(214, 51, 108, 0.06);
        margin-bottom: 1.2rem;
    }
    .hero-title {
        color: #9c1c48 !important;
        font-size: 1.85rem;
        font-weight: 700;
        margin-bottom: 0.25rem;
    }
    .hero-sub {
        color: #4b5563 !important;
        font-size: 0.98rem;
        margin-bottom: 0;
    }
    div.stButton > button {
        background-color: #ffffff;
        color: #9c1c48 !important;
        border: 1px solid #f3d5dc;
        border-radius: 12px;
        font-weight: 600;
    }
    div.stButton > button:hover {
        background-color: #ffe4ec;
        border-color: #d6336c;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# --- Load Trained Pipeline Safely ---
@st.cache_resource
def load_model():
    model_path = pathlib.Path(__file__).parent / "heart_model.joblib"
    return joblib.load(model_path)

model = load_model()
THRESHOLD = 0.40

# --- Header ---
st.markdown(
    """
    <div class="hero-card">
        <div class="hero-title">🫀 CardioGuard Risk Screening</div>
        <p class="hero-sub">
            Clinical heart disease risk estimation powered by Tuned Logistic Regression
            (<b>0.91 ROC-AUC</b> • <b>91.7% Recall</b> • Clinical Cutoff: <b>0.40</b>)
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- One-Click Sample Presets for Recruiters / Testers ---
if "preset" not in st.session_state:
    st.session_state.preset = "healthy"

col_p1, col_p2 = st.columns(2)
with col_p1:
    if st.button("✨ Load Healthy Sample Patient", use_container_width=True):
        st.session_state.preset = "healthy"
with col_p2:
    if st.button("⚠️ Load High-Risk Sample Patient", use_container_width=True):
        st.session_state.preset = "high_risk"

defaults = (
    {
        "age": 42, "sex": 0, "chest": 3, "rbp": 120, "chol": 209,
        "fbs": 0, "ecg": 0, "max_hr": 173, "exang": 0,
        "oldpeak": 0.0, "slope": 2, "vessels": 0, "thal": 3,
    }
    if st.session_state.preset == "healthy"
    else {
        "age": 58, "sex": 1, "chest": 4, "rbp": 150, "chol": 286,
        "fbs": 1, "ecg": 2, "max_hr": 116, "exang": 1,
        "oldpeak": 3.2, "slope": 2, "vessels": 2, "thal": 7,
    }
)

# --- Patient Diagnostic Form ---
st.subheader("Patient Diagnostic Inputs")

c1, c2 = st.columns(2)
with c1:
    age = st.slider("Age (years)", 20, 90, defaults["age"])
    sex = st.selectbox(
        "Biological Sex",
        options=[0, 1],
        index=[0, 1].index(defaults["sex"]),
        format_func=lambda x: "0 — Female" if x == 0 else "1 — Male",
    )
    chest_labels = {
        1: "1 — Typical Angina",
        2: "2 — Atypical Angina",
        3: "3 — Non-Anginal Pain",
        4: "4 — Asymptomatic",
    }
    chest = st.selectbox(
        "Chest Pain Type",
        options=[1, 2, 3, 4],
        index=[1, 2, 3, 4].index(defaults["chest"]),
        format_func=lambda x: chest_labels[x],
    )
    rbp = st.number_input("Resting Blood Pressure (mm Hg)", 80, 220, defaults["rbp"])
    chol = st.number_input("Serum Cholesterol (mg/dl)", 100, 600, defaults["chol"])
    fbs = st.selectbox(
        "Fasting Blood Sugar > 120 mg/dl",
        options=[0, 1],
        index=[0, 1].index(defaults["fbs"]),
        format_func=lambda x: "0 — False (<= 120)" if x == 0 else "1 — True (> 120)",
    )

with c2:
    ecg_labels = {
        0: "0 — Normal",
        1: "1 — ST-T Wave Abnormality",
        2: "2 — Left Ventricular Hypertrophy",
    }
    ecg = st.selectbox(
        "Resting ECG Results",
        options=[0, 1, 2],
        index=[0, 1, 2].index(defaults["ecg"]),
        format_func=lambda x: ecg_labels[x],
    )
    max_hr = st.slider("Max Heart Rate Achieved", 60, 220, defaults["max_hr"])
    exang = st.selectbox(
        "Exercise-Induced Angina",
        options=[0, 1],
        index=[0, 1].index(defaults["exang"]),
        format_func=lambda x: "0 — No" if x == 0 else "1 — Yes",
    )
    oldpeak = st.slider("ST Depression (Oldpeak)", 0.0, 6.5, float(defaults["oldpeak"]), step=0.1)
    slope_labels = {1: "1 — Upsloping", 2: "2 — Flat", 3: "3 — Downsloping"}
    slope = st.selectbox(
        "ST Slope",
        options=[1, 2, 3],
        index=[1, 2, 3].index(defaults["slope"]),
        format_func=lambda x: slope_labels[x],
    )
    vessels = st.selectbox(
        "Major Vessels Colored (0–3)",
        options=[0, 1, 2, 3],
        index=[0, 1, 2, 3].index(defaults["vessels"]),
    )
    thal_labels = {3: "3 — Normal", 6: "6 — Fixed Defect", 7: "7 — Reversible Defect"}
    thal = st.selectbox(
        "Thalassemia (Thal)",
        options=[3, 6, 7],
        index=[3, 6, 7].index(defaults["thal"]),
        format_func=lambda x: thal_labels[x],
    )

# --- Prediction Button ---
if st.button("🩺 Assess Heart Disease Risk", type="primary", use_container_width=True):
    input_df = pd.DataFrame([{
        "age": age,
        "sex": sex,
        "chest": chest,
        "resting_blood_pressure": rbp,
        "serum_cholestoral": chol,
        "fasting_blood_sugar": fbs,
        "resting_electrocardiographic_results": ecg,
        "maximum_heart_rate_achieved": max_hr,
        "exercise_induced_angina": exang,
        "oldpeak": oldpeak,
        "slope": slope,
        "number_of_major_vessels": vessels,
        "thal": thal,
    }])

    prob_sick = float(model.predict_proba(input_df)[0, 1])
    is_high_risk = prob_sick >= THRESHOLD

        if is_high_risk:
        st.markdown(
            f"""
            <div style="background:#fff1f2; border:1px solid #fecdd3; border-radius:16px; padding:1.3rem 1.5rem; margin-top:1rem;">
                <div style="color:#be123c; font-size:1.25rem; font-weight:700; margin-bottom:0.3rem;">
                    ⚠️ Elevated Heart Disease Risk Detected ({prob_sick * 100:.1f}%)
                </div>
                <div style="color:#4b5563; font-size:0.96rem;">
                    Exceeds the clinical screening threshold of <b>{THRESHOLD * 100:.0f}%</b>.
                    Recommend follow-up cardiology evaluation.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f"""
            <div style="background:#ecfdf5; border:1px solid #a7f3d0; border-radius:16px; padding:1.3rem 1.5rem; margin-top:1rem;">
                <div style="color:#047857; font-size:1.25rem; font-weight:700; margin-bottom:0.3rem;">
                    ✅ Low Heart Disease Risk ({prob_sick * 100:.1f}%)
                </div>
                <div style="color:#4b5563; font-size:0.96rem;">
                    Below the clinical screening threshold of <b>{THRESHOLD * 100:.0f}%</b>.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


    st.progress(min(max(prob_sick, 0.0), 1.0))

st.caption(
    "Educational ML portfolio project built with Scikit-Learn & Streamlit. "
    "Not intended for real medical diagnosis."
)
