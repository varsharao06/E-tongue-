# =========================================
# 🌿 Streamlit Herb Classification Dashboard
# =========================================
import streamlit as st
import pandas as pd
import numpy as np
import joblib
from datetime import datetime
import plotly.express as px

# =========================================
# 1️⃣ Load pre-trained ML models
# =========================================
rf_clf = joblib.load("rf_herb_model.pkl")
svm_reg = joblib.load("svm_quality_model.pkl")
iso_forest = joblib.load("iso_adulteration_model.pkl")
scaler = joblib.load("scaler.pkl")

# =========================================
# 2️⃣ Herb-to-Rasa Mapping
# =========================================
herb_to_rasa = {
    "Tulsi": ["katu", "tikta", "", "", "", ""],
    "Neem": ["tikta", "kashaya", "", "", "", ""],
    "Ashwagandha": ["tikta", "madhura", "", "", "", ""],
    "Turmeric": ["katu", "tikta", "", "", "", ""],
    "Amla": ["amla", "kashaya", "madhura", "", "", ""]
}
taste_types = ["katu","tikta","kashaya","madhura","amla","lavana"]

# =========================================
# 3️⃣ Initialize Session State for History
# =========================================
if 'history' not in st.session_state:
    st.session_state.history = pd.DataFrame(columns=[
        'timestamp', 'herb', 'confidence', 'quality', 'adulteration',
        'pH', 'temperature','conductivity','uv_vis','electrochemical','potentiostat'
    ])

# =========================================
# 4️⃣ Prediction Function
# =========================================
def predict_herb_rasa(sample_features):
    """Predict herb, quality, adulteration, rasa, and shelf-life"""
    x_df = pd.DataFrame([sample_features])
    x_df['conductivity_comp'] = x_df['conductivity'] / (1 + 0.02*(x_df['temperature']-25))
    features = ['pH','temperature','conductivity_comp','uv_vis','electrochemical','potentiostat']
    x_scaled = scaler.transform(x_df[features])
    
    # Herb prediction
    probs = rf_clf.predict_proba(x_scaled)[0]
    herb_pred = rf_clf.classes_[np.argmax(probs)]
    confidence = np.max(probs) * 100
    
    # Quality prediction
    quality_pred = svm_reg.predict(x_scaled)[0]
    
    # Adulteration
    adulteration_flag = iso_forest.predict(x_scaled)[0]  # -1 = outlier
    adulteration_status = "⚠️ Adulterated" if adulteration_flag==-1 else "✅ Normal"
    
    # Rasa profile
    rasa_profile = herb_to_rasa.get(herb_pred, [""]*6)
    rasa_values = [1 if taste in rasa_profile else 0 for taste in taste_types]
    
    # Shelf-life estimation (dummy logic)
    if quality_pred >= 80:
        shelf_life = "🟢 12 months"
    elif quality_pred >= 60:
        shelf_life = "🟡 6 months"
    else:
        shelf_life = "🔴 3 months"
    
    return herb_pred, confidence, quality_pred, adulteration_status, rasa_values, shelf_life

# =========================================
# 5️⃣ Sidebar: Manual Sensor Input Section
# =========================================
st.sidebar.header("📝 Manual Sensor Input")
pH = st.sidebar.slider("pH", 4.5, 8.0, 6.5, 0.1)
temperature = st.sidebar.slider("Temperature (°C)", 20.0, 35.0, 27.0, 0.1)
conductivity = st.sidebar.slider("Conductivity (µS/cm)", 500.0, 3000.0, 1500.0, 1.0)
uv_vis = st.sidebar.slider("UV-VIS Avg", 0.1, 1.0, 0.5, 0.01)
electrochemical = st.sidebar.slider("Electrochemical (V)", 1.0, 5.0, 3.0, 0.01)
potentiostat = st.sidebar.slider("Potentiostat (µA)", 5.0, 25.0, 15.0, 0.1)

if st.sidebar.button("Predict Herb"):
    sample = {
        'pH': float(pH),
        'temperature': float(temperature),
        'conductivity': float(conductivity),
        'uv_vis': float(uv_vis),
        'electrochemical': float(electrochemical),
        'potentiostat': float(potentiostat)
    }
    herb_pred, confidence, quality_pred, adulteration_status, rasa_values, shelf_life = predict_herb_rasa(sample)
    
    # Save to history
    st.session_state.history = pd.concat([
        st.session_state.history,
        pd.DataFrame([{
            'timestamp': datetime.now(),
            'herb': herb_pred,
            'confidence': confidence,
            'quality': quality_pred,
            'adulteration': adulteration_status,
            'pH': pH,
            'temperature': temperature,
            'conductivity': conductivity,
            'uv_vis': uv_vis,
            'electrochemical': electrochemical,
            'potentiostat': potentiostat
        }])
    ], ignore_index=True)
    
    # =========================================
    # 6️⃣ Results Display Section
    # =========================================
    st.markdown("## 🟩 Prediction Results")
    col1, col2, col3 = st.columns([1,1,2])
    with col1:
        st.metric("🌿 Herb", herb_pred)
        st.metric("🔬 Confidence", f"{confidence:.1f} %")
        st.metric("🏅 Quality Score", f"{quality_pred:.1f} %")
    with col2:
        st.metric("🧪 Adulteration", adulteration_status)
        st.metric("⏳ Shelf-life", shelf_life)
    with col3:
        st.markdown("**Rasa Profile:**")
        st.info(", ".join([taste for taste, val in zip(taste_types, rasa_values) if val==1]) or "N/A")
        rasa_df = pd.DataFrame({'Taste': taste_types, 'Value': rasa_values})
        fig = px.bar(rasa_df, x='Taste', y='Value', color='Taste', color_discrete_sequence=px.colors.qualitative.Set2)
        st.plotly_chart(fig, use_container_width=True)

# =========================================
# 7️⃣ Sidebar: Simulate One Random Sample Section
# =========================================
st.sidebar.header("🔄 Simulate One Random Sample")
if st.sidebar.button("Simulate Random Sample"):
    sample = {
        'pH': float(round(np.random.uniform(4.5, 8.0), 2)),
        'temperature': float(round(np.random.uniform(20, 35), 1)),
        'conductivity': float(round(np.random.uniform(500, 3000), 1)),
        'uv_vis': float(round(np.random.uniform(0.1, 1.0), 2)),
        'electrochemical': float(round(np.random.uniform(1.0, 5.0), 2)),
        'potentiostat': float(round(np.random.uniform(5, 25), 1))
    }
    herb_pred, confidence, quality_pred, adulteration_status, rasa_values, shelf_life = predict_herb_rasa(sample)
    st.session_state.history = pd.concat([
        st.session_state.history,
        pd.DataFrame([{
            'timestamp': datetime.now(),
            'herb': herb_pred,
            'confidence': confidence,
            'quality': quality_pred,
            'adulteration': adulteration_status,
            **sample
        }])
    ], ignore_index=True)
    st.success("✅ Simulated one random sample.")
    # Show results
    st.markdown("## 🟦 Simulated Sample Results")
    col1, col2, col3 = st.columns([1,1,2])
    with col1:
        st.metric("🌿 Herb", herb_pred)
        st.metric("🔬 Confidence", f"{confidence:.1f} %")
        st.metric("🏅 Quality Score", f"{quality_pred:.1f} %")
    with col2:
        st.metric("🧪 Adulteration", adulteration_status)
        st.metric("⏳ Shelf-life", shelf_life)
    with col3:
        st.markdown("**Rasa Profile:**")
        st.info(", ".join([taste for taste, val in zip(taste_types, rasa_values) if val==1]) or "N/A")
        rasa_df = pd.DataFrame({'Taste': taste_types, 'Value': rasa_values})
        fig = px.bar(rasa_df, x='Taste', y='Value', color='Taste', color_discrete_sequence=px.colors.qualitative.Set2)
        st.plotly_chart(fig, use_container_width=True)

# =========================================
# 8️⃣ Main Dashboard: Historical Results Section
# =========================================
st.markdown("---")
st.title("🌿 Real-time Herb Classification Dashboard")
st.markdown("### 📈 Historical Predictions")
st.dataframe(st.session_state.history)

# Export CSV
csv = st.session_state.history.to_csv(index=False).encode('utf-8')
st.download_button(
    label="💾 Export History as CSV",
    data=csv,
    file_name='herb_classification_history.csv',
    mime='text/csv',
)

# =========================================
# 9️⃣ Live Sensor Readings Display Section (Simulated)
# =========================================
st.markdown("---")
st.markdown("### 🔧 Live Sensor Readings (Simulated)")
live_data = pd.DataFrame([{
    'pH': float(round(np.random.uniform(4.5,8.0),2)),
    'temperature': float(round(np.random.uniform(20,35),1)),
    'conductivity': float(round(np.random.uniform(500,3000),1)),
    'uv_vis': float(round(np.random.uniform(0.1,1.0),2)),
    'electrochemical': float(round(np.random.uniform(1.0,5.0),2)),
    'potentiostat': float(round(np.random.uniform(5,25),1))
}])
st.table(live_data)
