import pickle
import numpy as np
import pandas as pd
from flask import Flask, request, render_template

app = Flask(__name__)

model = pickle.load(open('model.pkl', 'rb'))
scaler = pickle.load(open('scaler.pkl', 'rb'))
label_encoder = pickle.load(open('label_encoder.pkl', 'rb'))


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/about')
def about():
    return render_template('index.html', about_page=True)


@app.route('/predict', methods=['POST'])
def predict():
    try:
        age = float(request.form['age'])
        gender = request.form['gender']
        salary = float(request.form['salary'])

        if age < 18 or age > 100:
            return render_template('result.html', error='Age must be between 18 and 100.')
        if salary < 0:
            return render_template('result.html', error='Salary cannot be negative.')

        gender_encoded = label_encoder.transform([gender])[0]
        features = np.array([[age, gender_encoded, salary]])
        features_scaled = features.copy()
        features_scaled[:, [0, 2]] = scaler.transform(features[:, [0, 2]])

        prediction = model.predict(features_scaled)[0]
        probability = model.predict_proba(features_scaled)[0]

        return render_template(
            'result.html',
            prediction=int(prediction),
            probability=float(probability[1]),
            age=int(age),
            gender=gender,
            salary=f'{int(salary):,}'
        )

    except (ValueError, TypeError):
        return render_template('result.html', error='Please enter valid numeric values for Age and Salary.')
    except Exception as e:
        return render_template('result.html', error=f'An unexpected error occurred: {str(e)}')


if __name__ == '__main__':
    app.run(debug=True)
