from flask import Flask, render_template, request, jsonify
import joblib
import numpy as np
import os

app = Flask(__name__)

import json
import pandas as pd

df = pd.read_csv("weather_data.csv")
df.columns = df.columns.str.strip()
state_full_names = {
    "AN": "Andaman and Nicobar Islands",
    "AP": "Andhra Pradesh",
    "AR": "Arunachal Pradesh",
    "AS": "Assam",
    "BR": "Bihar",
    "CG": "Chhattisgarh",
    "CH": "Chandigarh",
    "DD": "Daman and Diu",
    "DL": "Delhi",
    "DN": "Dadra and Nagar Haveli",
    "GA": "Goa",
    "GJ": "Gujarat",
    "HP": "Himachal Pradesh",
    "HR": "Haryana",
    "JH": "Jharkhand",
    "JK": "Jammu and Kashmir",
    "KA": "Karnataka",
    "KL": "Kerala",
    "LA": "Ladakh",
    "MH": "Maharashtra",
    "ML": "Meghalaya",
    "MN": "Manipur",
    "MP": "Madhya Pradesh",
    "MZ": "Mizoram",
    "NL": "Nagaland",
    "OD": "Odisha",
    "PB": "Punjab",
    "RJ": "Rajasthan",
    "SK": "Sikkim",
    "TN": "Tamil Nadu",
    "TR": "Tripura",
    "UP": "Uttar Pradesh",
    "UT": "Uttarakhand",
    "WB": "West Bengal"
}
# Build hierarchical mapping
location_data = {}

for _, row in df.iterrows():
    state = row["state"]
    district = row["district"]
    station = row["station_name"]

    if state not in location_data:
        location_data[state] = {}

    if district not in location_data[state]:
        location_data[state][district] = []

    if station not in location_data[state][district]:
        location_data[state][district].append(station)

# Sort everything
for state in location_data:
    for district in location_data[state]:
        location_data[state][district].sort()

location_data = dict(sorted(location_data.items()))
# ============================================
# LOAD MODELS
# ============================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
models_path = os.path.join(BASE_DIR, "models")

rain_model = joblib.load(os.path.join(models_path, "rainfall_model.pkl"))
temp_model = joblib.load(os.path.join(models_path, "temperature_model.pkl"))
class_model = joblib.load(os.path.join(models_path, "rain_classifier.pkl"))
encoders = joblib.load(os.path.join(models_path, "encoders.pkl"))

# ============================================
# HOME PAGE
# ============================================

@app.route("/")
def home():
    return render_template(
        "index.html",
        location_data=json.dumps(location_data),
        seasons=sorted(df["season"].unique()),
        state_full_names=json.dumps(state_full_names)
    )
# ============================================
# PREDICTION API
# ============================================

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json

    # Encode categorical values
    station = encoders["station_name"].transform([data["station_name"]])[0]
    state = encoders["state"].transform([data["state"]])[0]
    district = encoders["district"].transform([data["district"]])[0]
    season = encoders["season"].transform([data["season"]])[0]
    month = encoders["month"].transform([data["month"]])[0]

    features = np.array([[
        month,
        season,
        station,
        state,
        district,
        data["min_temp"],
        data["max_temp"],
        data["wind_speed"],
        data["air_pressure"],
        data["elevation"],
        data["latitude"],
        data["longitude"],
        data["rain_lag1"],
        data["rain_lag3"],
        data["rain_lag5"],
        data["temp_lag1"],
        data["temp_lag3"],
        data["temp_lag5"],
        data["rain_3day_avg"],
        data["rain_7day_avg"],
        data["temp_3day_avg"],
        data["temp_7day_avg"]
    ]])

    rainfall_pred = rain_model.predict(features)[0]
    temp_pred = temp_model.predict(features)[0]
    rain_class = class_model.predict(features)[0]

    return jsonify({
        "predicted_rainfall": round(float(rainfall_pred), 2),
        "predicted_temperature": round(float(temp_pred), 2),
        "will_it_rain": "Yes" if rain_class == 1 else "No"
    })


if __name__ == "__main__":
    app.run(debug=True)