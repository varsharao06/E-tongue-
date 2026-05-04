# 🌿 Herb Taster: E-Tongue Sensor Dashboard

## Overview
**Smart India Hackathon 2025 (SIH2025) – Problem Statement ID: SIH25025**  

This project is a **prototype AI-enabled dashboard** for real-time herb classification, quality assessment, and adulteration detection using multi-sensor data. It integrates machine learning with sensor readings to visualize herb taste profiles (rasa), predict quality scores, and estimate shelf-life, aimed at standardizing Ayurvedic medicine quality.

---

## Features
- **Herb Classification:** Random Forest-based prediction for 5 herbs (Tulsi, Neem, Ashwagandha, Turmeric, Amla) with confidence scores.  
- **Quality Prediction:** SVM regression predicts quality (0–100%) with shelf-life estimation.  
- **Adulteration Detection:** Isolation Forest flags normal vs adulterated samples.  
- **Rasa Profile Visualization:** Bar charts for 6 taste types: Katu, Tikta, Kashaya, Madhura, Amla, Lavana.  
- **Real-time Simulation:** Manual sensor input or single random sample simulation.  
- **Historical Tracking:** Session-based storage and CSV export of predictions.  
- **Interactive Dashboard:** Streamlit interface with metrics, alerts, and charts.

---

## Dataset
Synthetic dataset of 1,000 samples for 5 herbs:
1. **Tulsi** – Katu, Tikta  
2. **Neem** – Tikta, Kashaya  
3. **Ashwagandha** – Tikta, Madhura  
4. **Turmeric** – Katu, Tikta  
5. **Amla** – Amla, Kashaya, Madhura  

---

## Tech Stack
- Python 3.12  
- Streamlit (Web Dashboard)  
- scikit-learn (Random Forest, SVR, Isolation Forest)  
- pandas, numpy  
- Plotly for interactive visualization  

---
