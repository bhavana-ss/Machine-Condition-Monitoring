"""Flask backend: serves the dashboard and predicts machine condition."""
import os

import joblib
import pandas as pd
from flask import Flask, jsonify, request, send_file

from train import FEATURES, train

app = Flask(__name__)
model = joblib.load("model.pkl") if os.path.exists("model.pkl") else train()


@app.get("/")
def home():
    return send_file("index.html")


@app.post("/predict")
def predict():
    data = request.get_json(silent=True) or {}
    try:
        row = pd.DataFrame([{f: float(data[f]) for f in FEATURES}])
    except (KeyError, TypeError, ValueError):
        return jsonify(error="Enter all four values as numbers"), 400
    risk = float(model.predict_proba(row)[0][1])
    return jsonify(status="Faulty" if risk >= 0.5 else "Normal", risk=round(risk * 100, 1))


if __name__ == "__main__":
    app.run(port=5000)
