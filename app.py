import streamlit as st
import numpy as np
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestClassifier

# Quick in-memory model training
@st.cache_resource
def get_model():
    np.random.seed(42)
    X = np.random.uniform([1, 40, 4, 50], [10, 100, 9, 100], size=(400, 4))
    y = ((X[:, 0] * 5 + X[:, 1] * 0.4 + X[:, 2] * 2 + X[:, 3] * 0.2) > 65).astype(int)
    clf = RandomForestClassifier(random_state=42)
    clf.fit(X, y)
    return clf

model = get_model()

st.title("🎓 AI Exam Readiness Predictor")
st.write("Enter your daily habits to check your readiness score:")

col1, col2 = st.columns(2)
with col1:
    study = st.slider("Daily Study Hours", 1.0, 10.0, 4.0, step=0.5)
    sleep = st.slider("Sleep Hours", 4.0, 10.0, 7.0, step=0.5)
with col2:
    quiz = st.slider("Past Quiz Score (%)", 0, 100, 70)
    attendance = st.slider("Attendance (%)", 0, 100, 80)

if st.button("Predict Score 🚀"):
    prob = model.predict_proba([[study, quiz, sleep, attendance]])[0][1] * 100
    st.subheader(f"Readiness Score: {prob:.1f}%")
    
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=prob,
        gauge={'axis': {'range': [0, 100]},
               'bar': {'color': "green" if prob >= 60 else "red"}}
    ))
    st.plotly_chart(fig)
