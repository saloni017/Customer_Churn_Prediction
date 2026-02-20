from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

# Load trained pipeline
model = joblib.load("models/model.pkl")

@app.route('/')
def home():
    return render_template("index.html")

@app.route('/predict', methods=['POST'])
def predict():
    try:
        age = float(request.form['age'])
        tenure = float(request.form['tenure'])
        monthly_logins = float(request.form['monthly_logins'])
        last_login = float(request.form['last_login'])
        monthly_fee = float(request.form['monthly_fee'])
        payment_failures = float(request.form['payment_failures'])
        support_tickets = float(request.form['support_tickets'])
        csat_score = float(request.form['csat_score'])

        features = np.array([[age, tenure, monthly_logins,
                              last_login, monthly_fee,
                              payment_failures, support_tickets,
                              csat_score]])

        prediction = model.predict(features)[0]
        probability = model.predict_proba(features)[0][1]

        if prediction == 1:
            result = f"⚠️ Customer Likely to Churn (Probability: {probability:.2f})"
            result_class = "danger"
        else:
            result = f"✅ Customer Not Likely to Churn (Probability: {probability:.2f})"
            result_class = "success"

    except Exception as e:
        result = f"Error: {str(e)}"
        result_class = "danger"

    return render_template("index.html",
                           prediction=result,
                           result_class=result_class)

if __name__ == "__main__":
    app.run()