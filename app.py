import streamlit as st
import joblib
import numpy as np
import pandas as pd
from groq import Groq

# Load model and encoder
model = joblib.load('aqi_model.pkl')
le = joblib.load('label_encoder.pkl')

# Page config
st.set_page_config(
    page_title="AQI Predictor",
    page_icon="🌍",
    layout="wide"
)

# Custom CSS for professional look
st.markdown("""
<style>
    /* Main background */
    .stApp {
        background: linear-gradient(135deg, #0a1628 0%, #1a2d4e 50%, #0d2137 100%);
    }
    
    /* Hide streamlit default elements */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    
    /* Hero section */
    .hero {
        background: linear-gradient(135deg, #065A82 0%, #1C7293 50%, #0D9488 100%);
        padding: 40px;
        border-radius: 20px;
        text-align: center;
        margin-bottom: 30px;
        box-shadow: 0 20px 60px rgba(0,0,0,0.4);
    }
    .hero h1 {
        color: white;
        font-size: 2.8em;
        font-weight: 800;
        margin: 0;
        letter-spacing: -1px;
    }
    .hero p {
        color: rgba(255,255,255,0.85);
        font-size: 1.1em;
        margin-top: 10px;
    }
    
    /* Stat cards */
    .stat-row {
        display: flex;
        gap: 15px;
        margin: 20px 0;
        justify-content: center;
    }
    .stat-card {
        background: rgba(255,255,255,0.08);
        border: 1px solid rgba(255,255,255,0.15);
        border-radius: 12px;
        padding: 15px 25px;
        text-align: center;
        backdrop-filter: blur(10px);
        flex: 1;
        max-width: 200px;
    }
    .stat-card .number {
        color: #4DD9AC;
        font-size: 1.8em;
        font-weight: 800;
    }
    .stat-card .label {
        color: rgba(255,255,255,0.7);
        font-size: 0.85em;
        margin-top: 4px;
    }
    
    /* Input card */
    .input-card {
        background: rgba(255,255,255,0.06);
        border: 1px solid rgba(255,255,255,0.12);
        border-radius: 16px;
        padding: 30px;
        backdrop-filter: blur(10px);
        margin-bottom: 20px;
    }
    .input-card h3 {
        color: white;
        margin-bottom: 5px;
    }
    .input-card p {
        color: rgba(255,255,255,0.6);
        font-size: 0.9em;
        margin-bottom: 20px;
    }
    
    /* Result cards */
    .result-good {
        background: linear-gradient(135deg, #065A1A, #0D9448);
        border-radius: 16px;
        padding: 25px;
        text-align: center;
        margin-top: 20px;
        box-shadow: 0 10px 40px rgba(13,148,72,0.3);
    }
    .result-moderate {
        background: linear-gradient(135deg, #5A4500, #B8860B);
        border-radius: 16px;
        padding: 25px;
        text-align: center;
        margin-top: 20px;
        box-shadow: 0 10px 40px rgba(184,134,11,0.3);
    }
    .result-unhealthy {
        background: linear-gradient(135deg, #5A1500, #B84400);
        border-radius: 16px;
        padding: 25px;
        text-align: center;
        margin-top: 20px;
        box-shadow: 0 10px 40px rgba(184,68,0,0.3);
    }
    .result-sensitive {
        background: linear-gradient(135deg, #5A2D00, #E07000);
        border-radius: 16px;
        padding: 25px;
        text-align: center;
        margin-top: 20px;
        box-shadow: 0 10px 40px rgba(224,112,0,0.3);
    }
    .result-very-unhealthy {
        background: linear-gradient(135deg, #3A0050, #800080);
        border-radius: 16px;
        padding: 25px;
        text-align: center;
        margin-top: 20px;
        box-shadow: 0 10px 40px rgba(128,0,128,0.3);
    }
    .result-hazardous {
        background: linear-gradient(135deg, #1A0000, #8B0000);
        border-radius: 16px;
        padding: 25px;
        text-align: center;
        margin-top: 20px;
        box-shadow: 0 10px 40px rgba(139,0,0,0.5);
    }
    .result-category {
        color: white;
        font-size: 2em;
        font-weight: 800;
        margin: 10px 0 5px 0;
    }
    .result-advice {
        color: rgba(255,255,255,0.85);
        font-size: 0.95em;
        margin-top: 10px;
    }
    
    /* NLP response card */
    .nlp-response {
        background: rgba(13, 148, 136, 0.15);
        border: 1px solid rgba(13, 148, 136, 0.4);
        border-radius: 16px;
        padding: 25px;
        margin-top: 20px;
        color: white;
    }
    .nlp-response h4 {
        color: #4DD9AC;
        margin-bottom: 10px;
    }

    /* Tab styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background: rgba(255,255,255,0.05);
        border-radius: 12px;
        padding: 5px;
    }
    .stTabs [data-baseweb="tab"] {
        color: rgba(255,255,255,0.6);
        border-radius: 8px;
        font-weight: 600;
    }
    .stTabs [aria-selected="true"] {
        background: rgba(13, 148, 136, 0.3) !important;
        color: white !important;
    }
    
    /* Input styling */
    .stNumberInput input, .stTextInput input, .stTextArea textarea {
        background: rgba(255,255,255,0.08) !important;
        border: 1px solid rgba(255,255,255,0.2) !important;
        color: white !important;
        border-radius: 10px !important;
    }
    label {
        color: rgba(255,255,255,0.8) !important;
        font-weight: 500 !important;
    }
    
    /* Button */
    .stButton button {
        background: linear-gradient(135deg, #065A82, #0D9488) !important;
        color: white !important;
        border: none !important;
        border-radius: 12px !important;
        font-weight: 700 !important;
        font-size: 1em !important;
        padding: 12px !important;
        transition: all 0.3s ease !important;
        box-shadow: 0 4px 20px rgba(6,90,130,0.4) !important;
    }
    .stButton button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 8px 30px rgba(6,90,130,0.6) !important;
    }
    
    /* Footer */
    .footer {
        background: rgba(255,255,255,0.04);
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 12px;
        padding: 20px;
        text-align: center;
        margin-top: 40px;
        color: rgba(255,255,255,0.5);
        font-size: 0.85em;
    }
    .footer span {
        color: rgba(255,255,255,0.8);
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)

# ── HERO SECTION ──────────────────────────────────────────────────
st.markdown("""
<div class="hero">
    <h1>🌍 Air Quality Predictor</h1>
    <p>Environmental & Pollution Analytics — Powered by Machine Learning & AI</p>
    <div class="stat-row">
        <div class="stat-card">
            <div class="number">99.89%</div>
            <div class="label">Model Accuracy</div>
        </div>
        <div class="stat-card">
            <div class="number">23,463</div>
            <div class="label">Cities Trained</div>
        </div>
        <div class="stat-card">
            <div class="number">6</div>
            <div class="label">AQI Categories</div>
        </div>
        <div class="stat-card">
            <div class="number">4</div>
            <div class="label">Pollutants</div>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

# ── TABS ──────────────────────────────────────────────────────────
tab1, tab2 = st.tabs(["🔢  Predict by Pollutant Values", "💬  Describe in Plain English"])

# ── TAB 1 ─────────────────────────────────────────────────────────
with tab1:
    st.markdown("""
    <div class="input-card">
        <h3>Enter Pollutant AQI Values</h3>
        <p>Input the concentration values for each pollutant to get an instant AQI category prediction from our trained Random Forest model.</p>
    </div>
    """, unsafe_allow_html=True)

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        co = st.number_input("🟤 CO AQI Value", min_value=0, max_value=500, value=0)
    with col2:
        ozone = st.number_input("🔵 Ozone AQI Value", min_value=0, max_value=500, value=0)
    with col3:
        no2 = st.number_input("🟠 NO2 AQI Value", min_value=0, max_value=500, value=0)
    with col4:
        pm25 = st.number_input("🔴 PM2.5 AQI Value", min_value=0, max_value=500, value=0)

    st.markdown("<br>", unsafe_allow_html=True)

    if st.button("🔍 Predict AQI Category", use_container_width=True):
        input_data = pd.DataFrame(
            [[co, ozone, no2, pm25]],
            columns=['CO AQI Value', 'Ozone AQI Value', 'NO2 AQI Value', 'PM2.5 AQI Value']
        )
        prediction = model.predict(input_data)
        category = le.inverse_transform(prediction)[0]

        icon_map = {
            "Good": "🟢", "Moderate": "🟡",
            "Unhealthy for Sensitive Groups": "🟠",
            "Unhealthy": "🔴", "Very Unhealthy": "🟣", "Hazardous": "⚫"
        }
        class_map = {
            "Good": "result-good", "Moderate": "result-moderate",
            "Unhealthy for Sensitive Groups": "result-sensitive",
            "Unhealthy": "result-unhealthy",
            "Very Unhealthy": "result-very-unhealthy",
            "Hazardous": "result-hazardous"
        }
        advice_map = {
            "Good": "✅ Air quality is satisfactory. Enjoy your outdoor activities freely!",
            "Moderate": "⚠️ Air quality is acceptable. Unusually sensitive people should consider limiting prolonged outdoor exertion.",
            "Unhealthy for Sensitive Groups": "⚠️ Sensitive groups should reduce prolonged outdoor exertion. Others can continue normal activity.",
            "Unhealthy": "🚨 Everyone may begin to experience health effects. Limit outdoor activity where possible.",
            "Very Unhealthy": "🚨 Health alert — everyone should avoid prolonged outdoor exertion.",
            "Hazardous": "🆘 Emergency conditions. Everyone should avoid all outdoor activity and stay indoors!"
        }

        css_class = class_map.get(category, "result-good")
        icon = icon_map.get(category, "🔵")
        advice = advice_map.get(category, "")

        st.markdown(f"""
        <div class="{css_class}">
            <div style="font-size:3em">{icon}</div>
            <div class="result-category">{category}</div>
            <div class="result-advice">{advice}</div>
        </div>
        """, unsafe_allow_html=True)

# ── TAB 2 ─────────────────────────────────────────────────────────
with tab2:
    st.markdown("""
    <div class="input-card">
        <h3>AI Air Quality Assistant</h3>
        <p>Describe the air conditions around you in plain English. Our AI will read your description and provide an expert health assessment.</p>
    </div>
    """, unsafe_allow_html=True)

    user_text = st.text_area(
        "Describe the air conditions:",
        placeholder='e.g. "The PM2.5 is very high today, CO seems moderate and visibility is low due to smog"',
        height=130
    )

    groq_key = st.text_input("🔑 Groq API Key:", type="password", placeholder="Enter your Groq API key")

    if st.button("🤖 Analyze Air Quality", use_container_width=True):
        if not user_text:
            st.warning("Please enter a description of the air conditions.")
        elif not groq_key:
            st.warning("Please enter your Groq API key.")
        else:
            with st.spinner("🌍 Analyzing air conditions..."):
                try:
                    client = Groq(api_key=groq_key)
                    response = client.chat.completions.create(
                        model="llama-3.3-70b-versatile",
                        messages=[
                            {
                                "role": "system",
                                "content": """You are an air quality expert assistant.
                                Respond in exactly 3 short sentences:
                                1. What the overall air quality is like
                                2. Which pollutant is the main concern
                                3. One simple health recommendation
                                Keep it simple, clear and friendly. No bullet points."""
                            },
                            {"role": "user", "content": user_text}
                        ]
                    )
                    ai_response = response.choices[0].message.content
                    st.markdown(f"""
                    <div class="nlp-response">
                        <h4>🌍 AI Air Quality Assessment</h4>
                        <p>{ai_response}</p>
                    </div>
                    """, unsafe_allow_html=True)
                except Exception as e:
                    st.error(f"Error connecting to Groq API. Please check your API key.")

# ── FOOTER ────────────────────────────────────────────────────────
st.markdown("""
<div class="footer">
    <p>Project by <span>Afsal CM · Anand Antony · Adith P R ·  T</span></p>
    <p><span>Nehru College of Engineering and Research</span> · Dataset: Global Air Pollution Dataset, Kaggle</p>
</div>
""", unsafe_allow_html=True)