import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os

# ---------- Загрузка модели ----------
model_path = "output/model.pkl"
scaler_path = "output/scaler.pkl"
if not os.path.exists(model_path) or not os.path.exists(scaler_path):
    st.error("Модель не найдена. Сначала запустите train.py")
    st.stop()

with open(model_path, "rb") as f:
    model = pickle.load(f)
with open(scaler_path, "rb") as f:
    scaler = pickle.load(f)

# ---------- Описание признаков ----------
feature_names = [
    "sex", "age", "arrival", "complaint", "pulse", "resp_rate",
    "sbp", "temp", "spo2"
]

# ---------- Интерфейс ----------
st.title("🚑 Система автоматического распределения пациентов")
st.markdown("Инструмент для медицинского персонала: введите данные пациента — получите категорию тяжести и рекомендации.")

col1, col2 = st.columns(2)
with col1:
    sex = st.selectbox("Пол", ["Женский", "Мужской"])
    sex_val = 0 if sex == "Женский" else 1
    age = st.number_input("Возраст (0–100)", 0, 100, 45)
    arrival = st.selectbox("Способ прибытия", ["Самостоятельно", "Скорая помощь", "Санавиация"])
    arrival_val = {"Самостоятельно": 0, "Скорая помощь": 1, "Санавиация": 2}[arrival]
    complaint = st.selectbox("Основная жалоба", ["Травма", "Боль в груди", "Одышка", "Другое"])
    complaint_val = {"Травма": 0, "Боль в груди": 1, "Одышка": 2, "Другое": 3}[complaint]

with col2:
    pulse = st.number_input("Пульс (уд/мин)", 40, 180, 80)
    resp_rate = st.number_input("Частота дыхания (в мин)", 8, 40, 18)
    sbp = st.number_input("Систолическое АД (мм рт.ст.)", 70, 220, 120)
    temp = st.number_input("Температура (°C)", 34.0, 42.0, 36.6, step=0.1)
    spo2 = st.number_input("Сатурация O2 (%)", 80, 100, 97)

# ---------- Предсказание ----------
input_data = np.array([[sex_val, age, arrival_val, complaint_val,
                        pulse, resp_rate, sbp, temp, spo2]])
input_scaled = scaler.transform(input_data)
pred = model.predict(input_scaled)[0]
proba = model.predict_proba(input_scaled)[0]

# Категории
categories = {
    0: "🔴 КРИТИЧЕСКАЯ",
    1: "🟠 ВЫСОКАЯ",
    2: "🟡 СРЕДНЯЯ",
    3: "🟢 НИЗКАЯ"
}
recommendations = {
    0: "Немедленная реанимация / вызов бригады.",
    1: "Приоритетное обследование в течение 15 минут.",
    2: "Обследование в течение 1 часа.",
    3: "Плановая консультация, может ожидать."
}

st.subheader("Результат")
st.markdown(f"### Прогнозируемая категория: {categories[pred]}")
st.write(f"Вероятности: крит. – {proba[0]:.1%}, выс. – {proba[1]:.1%}, сред. – {proba[2]:.1%}, низк. – {proba[3]:.1%}")
st.info(f"**Рекомендация:** {recommendations[pred]}")

# ---------- Бизнес-эффект ----------
if os.path.exists("output/business_metrics.txt"):
    with open("output/business_metrics.txt") as f:
        lines = f.readlines()
        saving = int(lines[2].split("=")[1])
        n_test = int(lines[3].split("=")[1])
    total_patients = int(n_test / 0.2) if n_test > 0 else 0
    st.success(f"💸 При использовании модели экономия может составить **${saving:,}** на каждые {total_patients} пациентов "
               f"по сравнению со стратегией «всех в реанимацию».")