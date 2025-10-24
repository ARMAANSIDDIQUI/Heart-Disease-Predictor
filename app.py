from flask import Flask, render_template, request
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from tensorflow.keras.models import load_model

app = Flask(__name__)

model = load_model('models/heart_disease_model.h5')
scaler = joblib.load('models/scaler.pkl')

data = pd.read_csv('heart.csv')
X = data.drop(columns=['target'])
y = data['target']

X_scaled = scaler.transform(X)
_, X_test, _, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42, stratify=y)

y_pred_prob = model.predict(X_test)
y_pred = (y_pred_prob > 0.5).astype(int).flatten()
test_accuracy = accuracy_score(y_test, y_pred) * 100

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/symptoms')
def symptoms():
    symptoms_list = [
        "Chest pain or discomfort",
        "Shortness of breath",
        "Pain in the neck, jaw, throat, upper abdomen, or back",
        "Fatigue and dizziness",
        "Swelling in the legs, ankles, or feet"
    ]
    return render_template('symptoms.html', symptoms=symptoms_list)

@app.route('/precautions')
def precautions():
    precautions_list = [
        "Eat a healthy, balanced diet",
        "Exercise regularly",
        "Quit smoking and limit alcohol",
        "Manage stress effectively",
        "Monitor blood pressure, cholesterol, and sugar levels"
    ]
    return render_template('precautions.html', precautions=precautions_list)

@app.route('/check', methods=['GET', 'POST'])
def check():
    if request.method == 'POST':
        try:
            features = [
                float(request.form['age']),
                float(request.form['sex']),
                float(request.form['cp']),
                float(request.form['trestbps']),
                float(request.form['chol']),
                float(request.form['fbs']),
                float(request.form['restecg']),
                float(request.form['thalach']),
                float(request.form['exang']),
                float(request.form['oldpeak']),
                float(request.form['slope']),
                float(request.form['ca']),
                float(request.form['thal'])
            ]
        except ValueError:
            return "Error: Invalid input. Please enter numeric values only."
        features_scaled = scaler.transform(np.array(features).reshape(1, -1))
        prediction = model.predict(features_scaled)
        result = "Heart Disease Detected" if prediction[0][0] > 0.5 else "No Heart Disease Detected"
        return render_template('result.html', result=result, accuracy=test_accuracy)
    return render_template('check.html')

if __name__ == '__main__':
    app.run(debug=True)
