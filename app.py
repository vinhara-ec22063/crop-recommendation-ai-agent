import os
import joblib
import pandas as pd
import requests
import streamlit as st
from google import genai
from google.genai import types

# --- 1. Load Model & Dataset (for Explainable AI) ---
@st.cache_resource
def load_assets():
    model = joblib.load("crop_model.joblib")
    df = pd.read_csv("Crop_recommendation.csv")
    return model, df

model, df = load_assets()
FEATURE_COLS = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]

# --- 2. Tool 1: Live Weather API (Open-Meteo - No API Key Needed) ---
def get_live_weather(city_name: str) -> dict:
    """Gets current temperature (°C), humidity (%), and recent rainfall (mm) for a given city name."""
    try:
        geo_url = f"https://geocoding-api.open-meteo.com/v1/search?name={city_name}&count=1"
        geo_res = requests.get(geo_url, timeout=10).json()

        if "results" not in geo_res or len(geo_res["results"]) == 0:
            return {"error": f"Could not find location: {city_name}"}

        lat = geo_res["results"][0]["latitude"]
        lon = geo_res["results"][0]["longitude"]
        resolved_name = geo_res["results"][0]["name"]

        weather_url = (
            f"https://api.open-meteo.com/v1/forecast?"
            f"latitude={lat}&longitude={lon}&current=temperature_2m,relative_humidity_2m,rain"
        )
        w_res = requests.get(weather_url, timeout=10).json()
        current = w_res.get("current", {})

        return {
            "city": resolved_name,
            "temperature": current.get("temperature_2m", 25.0),
            "humidity": current.get("relative_humidity_2m", 70.0),
            "rainfall": current.get("rain", 0.0),
            "note": "Current live weather fetched. For seasonal crops, mention if user wants to override rainfall with seasonal average.",
        }
    except Exception as e:
        return {"error": str(e)}

# --- 3. Tool 2: ML Prediction + Explainable AI Comparison ---
def predict_and_explain_crops(
    N: float,
    P: float,
    K: float,
    temperature: float,
    humidity: float,
    ph: float,
    rainfall: float,
) -> dict:
    """Predicts top 3 suitable crops using Random Forest and provides an Explainable AI comparison
    against the ideal average soil/weather values for the top crop."""
    input_data = [[N, P, K, temperature, humidity, ph, rainfall]]
    features_df = pd.DataFrame(input_data, columns=FEATURE_COLS)

    probs = model.predict_proba(features_df)[0]
    classes = model.classes_
    top_indices = probs.argsort()[-3:][::-1]

    recommendations = [
        {"crop": str(classes[i]), "confidence_percent": round(float(probs[i]) * 100, 2)}
        for i in top_indices
    ]

    # Explainable AI: Compare user inputs with ideal average of the #1 crop
    top_crop = recommendations[0]["crop"]
    ideal_avg = df[df["label"] == top_crop][FEATURE_COLS].mean()
    user_vals = {
        "N": N, "P": P, "K": K,
        "temperature": temperature, "humidity": humidity,
        "ph": ph, "rainfall": rainfall,
    }

    explanation = {}
    for col in FEATURE_COLS:
        avg_val = round(float(ideal_avg[col]), 2)
        u_val = float(user_vals[col])
        diff = round(u_val - avg_val, 2)
        status = "Optimal"
        if avg_val > 0:
            if u_val < avg_val * 0.85:
                status = "Low"
            elif u_val > avg_val * 1.15:
                status = "High"
        explanation[col] = {
            "user_value": u_val,
            "ideal_average": avg_val,
            "difference": diff,
            "status": status,
        }

    return {
        "top_recommendations": recommendations,
        "xai_comparison_for_top_crop": explanation,
    }

# --- 4. AI Agent Configuration ---
SYSTEM_INSTRUCTION = """
You are an intelligent agricultural Crop Recommendation AI Agent.
To recommend a crop, you need:
- Soil values: Nitrogen (N), Phosphorus (P), Potassium (K), and Soil pH
- Weather values: Temperature (°C), Humidity (%), and Rainfall (mm) — OR a city/location name so you can call `get_live_weather`.

Rules:
1. If the user provides a city/town name (e.g., Kandy, Kurunegala, Wattala), call `get_live_weather` first to get weather conditions.
2. If any required soil values (N, P, K, pH) are missing, politely ask the user for them before predicting. Do NOT guess.
3. Once you have all 7 values, call `predict_and_explain_crops`.
4. Present the top 3 ranked crops with confidence percentages.
5. Using `xai_comparison_for_top_crop`, clearly explain *why* the top crop matches and give simple, actionable soil tips if any nutrient/pH is Low or High.
6. Always reply in the selected language provided in the prompt instructions.
"""

api_key = os.environ.get("GEMINI_API_KEY", "YOUR_GEMINI_API_KEY_HERE")
client = genai.Client(api_key=api_key)

# --- 5. Simple & Clean Streamlit UI ---
st.set_page_config(page_title="Crop Recommendation AI Agent", page_icon="🌱", layout="wide")

with st.sidebar:
    lang = st.radio("🌐 Language / භාෂාව", ["English", "සිංහල"])
    st.divider()
    st.header("🔍 Explainable AI Insights")
    st.caption("Feature Importance (Random Forest)")
    imp_df = pd.DataFrame(
        {"Feature": FEATURE_COLS, "Importance": model.feature_importances_}
    ).sort_values(by="Importance", ascending=False)
    st.bar_chart(imp_df.set_index("Feature"))
    st.divider()
    st.markdown("**Model Accuracy:** `99.32%`")
    st.markdown("**Weather API:** Open-Meteo (Live)")
    st.markdown(
        "**Example prompt:**\n> *My soil has N=90, P=42, K=43, pH=6.5 in Kurunegala. What crop should I grow?*"
    )

st.title("🌱 Crop Recommendation AI Agent")
st.caption("ML Prediction + Live Weather API + Explainable AI (XAI)")

if "chat" not in st.session_state:
    st.session_state.chat = client.chats.create(
        model="gemini-3.5-flash-lite",
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            tools=[get_live_weather, predict_and_explain_crops],
            temperature=0.2,
        ),
    )
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "Hello! Select your language in the sidebar, then tell me your soil conditions (**N, P, K, pH**) and either your **weather data** or your **city name** (e.g., *Kandy*, *Kurunegala*).",
        }
    ]

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if user_input := st.chat_input(
    "Enter your soil values and city/weather..."
    if lang == "English"
    else "ඔබේ පසේ දත්ත සහ නගරය/කාලගුණය ඇතුළත් කරන්න..."
):
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        spinner_text = (
            "Fetching weather & analyzing soil..."
            if lang == "English"
            else "කාලගුණය හා පසේ දත්ත පරීක්ෂා කරමින්..."
        )
        with st.spinner(spinner_text):
            prompt_with_lang = f"[Reply strictly in {lang}] {user_input}"
            response = st.session_state.chat.send_message(prompt_with_lang)
            reply = response.text
            st.markdown(reply)

    st.session_state.messages.append({"role": "assistant", "content": reply})