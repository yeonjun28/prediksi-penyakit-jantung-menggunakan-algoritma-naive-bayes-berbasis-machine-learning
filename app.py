import streamlit as st
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, precision_score, recall_score

# =============================
# JUDUL APLIKASI
# =============================
st.title("Prediksi Penyakit Jantung")
st.write("Aplikasi pendukung prediksi penyakit jantung menggunakan algoritma Naive Bayes")

# =============================
# LOAD DATASET
# =============================
df = pd.read_csv("heart.csv")

st.subheader("Dataset")
st.dataframe(df.head())

# =============================
# PREPROCESSING (ENCODING)
# =============================
encoder = LabelEncoder()
for col in df.select_dtypes(include=["object"]).columns:
    df[col] = encoder.fit_transform(df[col])

# =============================
# PEMISAHAN FITUR & TARGET
# =============================
X = df.drop("HeartDisease", axis=1)
y = df["HeartDisease"]

# =============================
# PEMBAGIAN DATA
# =============================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# =============================
# TRAINING MODEL
# =============================
model = GaussianNB()
model.fit(X_train, y_train)

# =============================
# EVALUASI MODEL
# =============================
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)

st.subheader("Evaluasi Model")
st.metric("Accuracy", f"{accuracy*100:.2f}%")
st.metric("Precision", f"{precision*100:.2f}%")
st.metric("Recall", f"{recall*100:.2f}%")

# =============================
# INPUT DATA PASIEN
# =============================
st.subheader("Input Data Pasien")

age = st.number_input("Age", min_value=1, max_value=120)
sex = st.selectbox("Sex", ["M", "F"])
cp = st.selectbox("Chest Pain Type", ["ATA", "NAP", "ASY", "TA"])
rbp = st.number_input("Resting Blood Pressure")
chol = st.number_input("Cholesterol")
fbs = st.selectbox("Fasting Blood Sugar", [0, 1])
ecg = st.selectbox("Resting ECG", ["Normal", "ST", "LVH"])
maxhr = st.number_input("Max Heart Rate")
exang = st.selectbox("Exercise Angina", ["Y", "N"])
oldpeak = st.number_input("Oldpeak")
slope = st.selectbox("ST Slope", ["Up", "Flat", "Down"])

# =============================
# ENCODING INPUT USER
# =============================
input_data = pd.DataFrame([[
    age,
    1 if sex == "M" else 0,
    ["ATA", "NAP", "ASY", "TA"].index(cp),
    rbp,
    chol,
    fbs,
    ["Normal", "ST", "LVH"].index(ecg),
    maxhr,
    1 if exang == "Y" else 0,
    oldpeak,
    ["Up", "Flat", "Down"].index(slope)
]], columns=X.columns)

# =============================
# PREDIKSI
# =============================
if st.button("Prediksi"):
    pred = model.predict(input_data)
    prob = model.predict_proba(input_data)

    st.subheader("Hasil Prediksi")

    if pred[0] == 1:
        st.error("Terindikasi Penyakit Jantung")
    else:
        st.success("Tidak Terindikasi Penyakit Jantung")

    st.write(f"Probabilitas Tidak Sakit: {prob[0][0]*100:.2f}%")
    st.write(f"Probabilitas Sakit: {prob[0][1]*100:.2f}%")
