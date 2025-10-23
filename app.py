from flask import Flask, render_template, request
import pickle
import numpy as np
import pandas as pd
import os

app = Flask(__name__)

# Load the trained model
model = pickle.load(open("model.pkl", "rb"))

# File to store monitoring data
MONITOR_FILE = "monitoring_data.csv"

# Home route
@app.route('/')
def home():
    # Load existing monitoring data
    if os.path.exists(MONITOR_FILE):
        df = pd.read_csv(MONITOR_FILE)
        records = df.values.tolist()
    else:
        records = []
    return render_template('index.html', prediction_text=None, records=records)

# Predict route
@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Convert input values to float
        data = [float(x) for x in request.form.values()]
        final_input = np.array([data])
        
        # Predict using the model
        output = model.predict(final_input)[0]
        result = "⚠️ High Risk of Diabetes" if output == 1 else "✅ Low Risk of Diabetes"

        # Save the record for monitoring
        record = data + [result]
        columns = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness',
                   'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age', 'Result']
        df_new = pd.DataFrame([record], columns=columns)

        if not os.path.exists(MONITOR_FILE):
            df_new.to_csv(MONITOR_FILE, index=False)
        else:
            df_new.to_csv(MONITOR_FILE, mode='a', index=False, header=False)

        # Read all monitoring data
        df_all = pd.read_csv(MONITOR_FILE)
        records = df_all.values.tolist()

        return render_template('index.html', prediction_text=result, records=records)

    except ValueError:
        # Handle invalid input
        if os.path.exists(MONITOR_FILE):
            df = pd.read_csv(MONITOR_FILE)
            records = df.values.tolist()
        else:
            records = []
        return render_template('index.html', prediction_text="⚠️ Invalid input!", records=records)

if __name__ == "__main__":
    app.run(debug=True)
