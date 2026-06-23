from flask import Flask, render_template, request
import pickle
import pandas as pd
import numpy as np

app = Flask(__name__)

# Memuat model dan scaler
try:
    with open('model.pkl', 'rb') as f:
        loaded_object = pickle.load(f)
        
        # Cek apakah file pickle berupa dictionary atau langsung objek model
        if isinstance(loaded_object, dict):
            print("INFO: model.pkl adalah 'dict'. Mengambil objek model di dalamnya...")
            print("Keys yang tersedia di model.pkl:", list(loaded_object.keys()))
            
            # Mencari key yang paling umum digunakan untuk menyimpan model
            if 'model' in loaded_object:
                model = loaded_object['model']
            elif 'classifier' in loaded_object:
                model = loaded_object['classifier']
            else:
                # Jika key tidak ditebak, ambil key pertama sebagai fallback
                first_key = list(loaded_object.keys())[0]
                model = loaded_object[first_key]
                print(f"Peringatan: Menggunakan key '{first_key}' untuk model.")
        else:
            model = loaded_object

    with open('scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
        
except FileNotFoundError:
    print("Peringatan: File model.pkl atau scaler.pkl belum ditemukan!")
    model = None
    scaler = None

model_names = {
    'decision_tree': 'Decision Tree'
}

@app.route('/')
def index():
    return render_template('index.html', model_names=model_names, prediction=None)

@app.route('/predict', methods=['POST'])
def predict():
    prediction_text = ""
    status_class = "warning"
    raw_data = {}
    
    if request.method == 'POST':
        try:
            raw_data = {
                'Pregnancies': int(request.form.get('pregnancies', 0)),
                'Glucose': float(request.form.get('glucose', 0)),
                'BloodPressure': float(request.form.get('blood_pressure', 0)),
                'SkinThickness': float(request.form.get('skin_thickness', 0)),
                'Insulin': float(request.form.get('insulin', 0)),
                'BMI': float(request.form.get('bmi', 0)),
                'DiabetesPedigreeFunction': float(request.form.get('diabetes_pedigree', 0)),
                'Age': int(request.form.get('age', 0))
            }
            
            df = pd.DataFrame([raw_data])
            
            if scaler is not None and model is not None:
                features_scaled = scaler.transform(df)
                
                # Tambahan pengecekan sebelum memanggil .predict()
                if hasattr(model, 'predict'):
                    pred_code = model.predict(features_scaled)[0]
                    
                    if pred_code == 1:
                        prediction_text = "Diabetic (Positif Diabetes)"
                        status_class = "danger"
                    else:
                        prediction_text = "Non-Diabetic (Negatif Diabetes)"
                        status_class = "success"
                else:
                    prediction_text = f"Error: Objek yang dimuat bertipe '{type(model).__name__}' dan tidak memiliki fungsi 'predict'."
                    status_class = "warning"
            else:
                prediction_text = "Error: Model / Scaler file tidak termuat di server."
                status_class = "warning"
                
        except Exception as e:
            prediction_text = f"Terjadi kesalahan pemrosesan data: {str(e)}"
            status_class = "warning"
            raw_data = {}

        return render_template(
            'index.html', 
            model_names=model_names, 
            prediction=prediction_text, 
            status_class=status_class,
            form_data=request.form
        )

if __name__ == '__main__':
    app.run(debug=True)