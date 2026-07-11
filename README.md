# 🌍 Air Quality Prediction & Analysis

A Machine Learning web application that predicts Air Quality Index (AQI) categories from pollutant concentration data.

## 🔗 Live Demo
[Click here to try the app](https://aqi-predictor-jpxaknbmnuxdtxhocd2z67.streamlit.app)

## 📌 Domain
Environmental and Pollution Analytics

## 🎯 What it does
- Predicts AQI Category (Good, Moderate, Unhealthy, Hazardous etc.) from pollutant values
- AI-powered NLP assistant that understands plain English descriptions of air conditions
- Built with a Random Forest model achieving **99.89% accuracy**

## 🧪 Tech Stack
- Python
- Scikit-learn (Random Forest Classifier)
- Pandas, Matplotlib, Seaborn
- Groq API (LLaMA 3.3) for NLP
- Streamlit for frontend
- Google Colab for development

## 📊 Dataset
Global Air Pollution Dataset — Kaggle
- 23,463 city-level records
- 6 AQI categories
- 4 key pollutants: CO, Ozone, NO2, PM2.5

## 📈 Model Performance
| Algorithm | Accuracy |
|-----------|----------|
| Random Forest | 99.89% |
| Decision Tree | 99.83% |
| K-Nearest Neighbors | 99.04% |

## 🔬 Key Finding
PM2.5 has a 0.98 correlation with AQI Value — confirmed as the dominant driver of air quality by both correlation analysis and model feature importance.

## created by
- Afsal CM
## Team members
- Anand Antony
- Adith P R

## 🏫 College
Nehru College of Engineering and Research

## 🚀 Future Improvements
- Handle class imbalance using SMOTE
- Incorporate time-series data from OpenAQ
- Deploy as a full-stack web application