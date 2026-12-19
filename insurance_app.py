import json
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Prediksi Biaya Asuransi",
    page_icon="💰",
    layout="centered"
)

MODEL_PATH = "insurance_pipeline.pkl"
INFO_PATH = "model_info.json"

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

try:
    model = load_model()
except FileNotFoundError:
    st.error(f"File model '{MODEL_PATH}' tidak ditemukan.")
    st.stop()
except Exception as e:
    st.error(f"Model gagal dimuat: {e}")
    st.stop()

try:
    with open(INFO_PATH, "r", encoding="utf-8") as f:
        info = json.load(f)
except Exception:
    info = None

st.title("💰 Prediksi Biaya Asuransi Kesehatan")
st.write(
    "Masukkan karakteristik peserta untuk memprediksi biaya medis (`charges`) "
    "berdasarkan model regresi linear."
)

age = st.number_input("Usia", min_value=0, max_value=120, value=35, step=1)
sex = st.selectbox("Jenis Kelamin", ["male", "female"])
bmi = st.number_input("BMI", min_value=0.0, max_value=80.0, value=27.0, step=0.1)
children = st.number_input("Jumlah Anak/Tanggungan", min_value=0, max_value=20, value=2, step=1)
smoker = st.radio("Status Merokok", ["no", "yes"], horizontal=True)
region = st.selectbox("Wilayah", ["northeast", "northwest", "southeast", "southwest"])

if st.button("Prediksi Charges"):
    errors = []
    if age < 18 or age > 100:
        errors.append("Usia harus berada pada rentang 18–100 tahun.")
    if bmi < 10 or bmi > 80:
        errors.append("BMI harus berada pada rentang 10–80.")
    if children < 0 or children > 20:
        errors.append("Jumlah tanggungan tidak valid.")

    if errors:
        for err in errors:
            st.error(err)
    else:
        data = pd.DataFrame([{
            "age": age,
            "sex": sex,
            "bmi": bmi,
            "children": children,
            "smoker": smoker,
            "region": region
        }])

        try:
            pred = float(model.predict(data)[0])
        except Exception as e:
            st.error(f"Prediksi gagal dilakukan: {e}")
        else:
            pred = max(pred, 0.0)
            st.subheader("Hasil Prediksi")
            st.metric("Perkiraan Charges", f"USD {pred:,.2f}")

            ringkasan = pd.DataFrame({
                "Input": ["Age", "BMI", "Children"],
                "Nilai": [age, bmi, children]
            })
            st.bar_chart(ringkasan.set_index("Input"))

st.divider()
st.subheader("Informasi Model")
if info:
    st.write(f"**Algoritma:** {info.get('algorithm','-')}")
    st.write(f"**Dataset:** {info.get('dataset','-')}")
    st.write(f"**Jumlah data:** {info.get('rows','-')}")
    st.write(f"**Target:** `{info.get('target','-')}`")
    c1, c2, c3 = st.columns(3)
    c1.metric("R²", f"{info.get('r2',0):.4f}")
    c2.metric("MAE", f"{info.get('mae',0):,.2f}")
    c3.metric("RMSE", f"{info.get('rmse',0):,.2f}")
else:
    st.info("Informasi metrik model belum tersedia.")

st.caption("Hasil prediksi merupakan estimasi berdasarkan pola pada dataset latihan.")
