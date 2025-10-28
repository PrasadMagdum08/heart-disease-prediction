
from flask import Flask, render_template, request
import pickle
import numpy as np
import pandas as pd

app = Flask(__name__)

# Load the model data
with open('model.pkl', 'rb') as f:
    model_data = pickle.load(f)

model = model_data["model"]
scaler = model_data["scaler"]
model_columns = model_data["columns"]

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    # Get the input from the form
    age = int(request.form['age'])
    sex = int(request.form['sex'])
    cp = int(request.form['cp'])
    trestbps = int(request.form['trestbps'])
    chol = int(request.form['chol'])
    fbs = int(request.form['fbs'])
    restecg = int(request.form['restecg'])
    thalach = int(request.form['thalach'])
    exang = int(request.form['exang'])
    oldpeak = float(request.form['oldpeak'])
    slope = int(request.form['slope'])
    ca = int(request.form['ca'])
    thal = int(request.form['thal'])

    # Create a dataframe for the input, initialized with zeros for all expected columns
    input_data = pd.DataFrame(np.zeros((1, len(model_columns))), columns=model_columns)

    # Populate the dataframe with numerical features
    input_data['age'] = age
    input_data['trestbps'] = trestbps
    input_data['chol'] = chol
    input_data['thalach'] = thalach
    input_data['oldpeak'] = oldpeak

    # Populate the dataframe with one-hot encoded categorical features
    # Check if the column exists before assigning to avoid KeyError if a category wasn't in training data
    if f'sex_{sex}' in input_data.columns:
        input_data[f'sex_{sex}'] = 1
    if f'cp_{cp}' in input_data.columns:
        input_data[f'cp_{cp}'] = 1
    if f'fbs_{fbs}' in input_data.columns:
        input_data[f'fbs_{fbs}'] = 1
    if f'restecg_{restecg}' in input_data.columns:
        input_data[f'restecg_{restecg}'] = 1
    if f'exang_{exang}' in input_data.columns:
        input_data[f'exang_{exang}'] = 1
    if f'slope_{slope}' in input_data.columns:
        input_data[f'slope_{slope}'] = 1
    if f'ca_{ca}' in input_data.columns:
        input_data[f'ca_{ca}'] = 1
    if f'thal_{thal}' in input_data.columns:
        input_data[f'thal_{thal}'] = 1

    # Scale the numerical features using the loaded scaler
    columns_to_scale = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak']
    input_data[columns_to_scale] = scaler.transform(input_data[columns_to_scale])

    # Make prediction
    prediction = model.predict(input_data)

    return render_template('result.html', prediction=prediction)

if __name__ == '__main__':
    app.run(debug=True)
