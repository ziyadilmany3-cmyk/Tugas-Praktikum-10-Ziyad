# Prediksi Biaya Asuransi Kesehatan

Tugas Praktikum 10 Data Mining — deployment model regresi menggunakan Streamlit.

## Dataset
Medical Cost Personal Dataset (Insurance)

Fitur:
- age
- sex
- bmi
- children
- smoker
- region

Target: `charges`

## Model
Pipeline Scikit-learn:
- StandardScaler untuk fitur numerik
- OneHotEncoder untuk fitur kategorikal
- LinearRegression

## Menjalankan aplikasi
```bash
pip install -r requirements.txt
streamlit run insurance_app.py
```

## File deployment
- `insurance_app.py`
- `insurance_pipeline.pkl`
- `model_info.json`
- `requirements.txt`
- `README.md`
