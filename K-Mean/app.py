from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import joblib
import numpy as np

# --- Khởi tạo Flask ---
app = Flask(__name__)
CORS(app)

# --- Load model và encoders ---
kmeans = joblib.load("kmeans_model.pkl")
le_gender = joblib.load("gender_encoder.pkl")
le_prof = joblib.load("profession_encoder.pkl")

# --- Map cluster sang nhãn ---
cluster_labels = {
    0: "High Income - High Spending (VIP)",
    1: "Low Income - Low Spending",
    2: "Low Income - High Spending",
    3: "High Income - Low Spending",
    4: "Middle Income - Moderate Spending"
}

# --- Route giao diện ---
@app.route("/")
def index():
    return render_template("index.html")

# --- Route predict ---
@app.route("/predict", methods=["POST"])
def predict():
    data = request.json

    try:
        # Lấy 7 thuộc tính từ JSON
        gender = le_gender.transform([data['Gender']])[0]
        profession = le_prof.transform([data['Profession']])[0]
        age = float(data['Age'])
        income = float(data['AnnualIncome'])
        spending = float(data['SpendingScore'])
        experience = float(data['WorkExperience'])
        family_size = float(data['FamilySize'])

        # Tạo input cho model
        X_input = np.array([[gender, age, income, spending, profession, experience, family_size]])

        # Dự đoán cluster
        cluster = kmeans.predict(X_input)[0]
        segment = cluster_labels[cluster]

        return jsonify({"cluster": int(cluster), "segment": segment})

    except Exception as e:
        return jsonify({"error": str(e)}), 400

# --- Chạy Flask ---
if __name__ == "__main__":
    app.run(debug=True)
