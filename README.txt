# 🌱 Crop Recommendation AI Agent

## Project Overview
This project is an intelligent agricultural **Crop Recommendation AI Agent** that combines Machine Learning (ML), real-time weather integration, Explainable AI (XAI), and a conversational LLM interface to help farmers and users select the most suitable crops for their land.

Using soil parameters (**Nitrogen, Phosphorus, Potassium, and pH**) along with weather conditions (**Temperature, Humidity, and Rainfall**—either entered manually or fetched live via a city name), the system predicts the top 3 recommended crops, explains *why* the top crop matches the given conditions, and provides actionable soil improvement tips in **English or Sinhala**.

---

## Key Features
- **High-Accuracy ML Model:** Trained a **Random Forest Classifier** on the `Crop_recommendation.csv` dataset achieving **99.32% accuracy** (compared against Decision Tree and KNN models).
- **Live Weather API Integration:** Uses the free **Open-Meteo API** (no API key required) to automatically fetch real-time temperature, humidity, and recent rainfall for any given city/town.
- **Explainable AI (XAI):**
  - Compares the user's input values against the ideal dataset average for the #1 recommended crop (`Low`, `High`, or `Optimal`) and suggests soil adjustments.
  - Displays a **Feature Importance bar chart** in the sidebar to show which soil/weather factors influence predictions most.
- **Bilingual Conversational UI:** Built with **Streamlit** and **Google Gemini (`gemini-3.5-flash-lite`)** with a sidebar **English / සිංහල** language selector. Missing soil parameters are politely requested before making predictions.

---

## Tech Stack
- **Language:** Python
- **Machine Learning & Data:** Scikit-Learn, Pandas, Joblib
- **AI Agent / LLM:** Google GenAI (`google-genai` SDK — `gemini-3.5-flash-lite`)
- **Weather API:** Open-Meteo API (`requests`)
- **Web Interface:** Streamlit
- **Visualization:** Matplotlib, Seaborn

---

## Project Files
- `app.py` — Main Streamlit web application containing the AI Agent, Live Weather tool, XAI logic, and UI.
- `crop_model.joblib` — Trained Random Forest model file.
- `Crop_recommendation.csv` — Dataset used for training and Explainable AI comparisons.
- `*.ipynb` — Jupyter Notebook used for data preprocessing, model training, comparison, and evaluation charts.
- `requirements.txt` — List of required Python libraries.
- `model_comparison.png`, `confusion_matrix.png`, `feature_importance.png` — Model evaluation visualizations.

---

## Setup & Running Instructions

1. Install dependencies:
   pip install -r requirements.txt

2. Set your Gemini API Key in `app.py` (replace "YOUR_GEMINI_API_KEY_HERE")
   OR set it as an environment variable:
   set GEMINI_API_KEY=your_api_key_here

3. Run the Streamlit app:
   streamlit run app.py