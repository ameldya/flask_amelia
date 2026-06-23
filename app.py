from flask import Flask, render_template, request
import pickle
import pandas as pd
import numpy as np

app = Flask(__name__)

# Memuat model dan scaler yang telah ditraining sebelumnya
with open('model.pkl', 'rb') as f:
    model = pickle.load(f)

with open('scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)

# Pilihan model untuk ditampilkan di halaman web
model_names = {
    'decision_tree': 'Decision Tree'
}

@app.route('/')
def index():
    return render_template('index.html', model_names=model_names)

@app.route('/predict', methods=['POST'])
def predict():
    if request.method == 'POST':
        # Mengambil data masukan dari form HTML
        data = {
            'Pregnancies': int(request.form['pregnancies']),
            'Glucose': int(request.form['glucose']),
            'BloodPressure': int(request.form['blood_pressure']),
            'SkinThickness': int(request.form['skin_thickness']),
            'Insulin': int(request.form['insulin']),
            'BMI': float(request.form['bmi']),
            'DiabetesPedigreeFunction': float(request.form['diabetes_pedigree']),
            'Age': int(request.form['age'])
        }
        
        # Konversi ke DataFrame agar sesuai dengan format saat training
        df = pd.DataFrame([data])
        
        # Lakukan standardisasi fitur menggunakan scaler
        df_scaled = scaler.transform(df)
        
        # Melakukan prediksi
        prediction_code = model.predict(df_scaled)[0]
        
        # Konversi hasil kode prediksi menjadi teks deskriptif
        if prediction_code == 1:
            prediction_result = "Diabetic"
        else:
            prediction_result = "Non-Diabetic"
            
        return render_template('index.html', model_names=model_names, prediction=prediction_result)

if __name__ == '__main__':
    app.run(debug=True)