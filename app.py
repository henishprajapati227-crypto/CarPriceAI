"""Flask web app for Indian Used Car Price Prediction."""
from pathlib import Path
import json
import joblib
import pandas as pd
from flask import Flask, render_template, request, jsonify

BASE = Path(__file__).resolve().parent
MODEL_PATH = BASE / "models" / "car_price_model.pkl"
METRICS_PATH = BASE / "models" / "model_metrics.json"
app = Flask(__name__)
_model = None
_metrics = None

def get_model():
    global _model
    if _model is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError("Model not trained. Run python train_model.py first.")
        _model = joblib.load(MODEL_PATH)
    return _model

def get_metrics():
    global _metrics
    if _metrics is None:
        if not METRICS_PATH.exists():
            raise FileNotFoundError("Metrics missing. Run python train_model.py first.")
        _metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    return _metrics

@app.route("/")
def home():
    try:
        metrics = get_metrics()
    except Exception:
        metrics = None
    return render_template("index.html", metrics=metrics)

@app.route("/api/meta")
def meta():
    try:
        m = get_metrics()
        return jsonify({"success": True, "input_options": m["input_options"], "numeric_ranges": m["numeric_ranges"], "dataset_info": m["dataset_info"]})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 503

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json(silent=True) or request.form.to_dict()
        required = ["name", "year", "km_driven", "fuel", "seller_type", "transmission", "owner", "mileage", "engine", "max_power", "seats"]
        missing = [k for k in required if str(data.get(k, "")).strip() == ""]
        if missing:
            return jsonify({"success": False, "error": "Please complete all fields: " + ", ".join(missing)}), 400
        row = {
            "name": str(data["name"]).strip(), "year": float(data["year"]),
            "km_driven": float(data["km_driven"]), "fuel": str(data["fuel"]),
            "seller_type": str(data["seller_type"]), "transmission": str(data["transmission"]),
            "owner": str(data["owner"]), "mileage": float(data["mileage"]),
            "engine": float(data["engine"]), "max_power": float(data["max_power"]),
            "seats": float(data["seats"]), "car_age": 2026 - float(data["year"]),
        }
        prediction = max(0, float(get_model().predict(pd.DataFrame([row]))[0]))
        return jsonify({"success": True, "predicted_price": round(prediction), "currency": "INR", "model": get_metrics()["best_model"]})
    except ValueError:
        return jsonify({"success": False, "error": "Numeric fields must contain valid numbers."}), 400
    except Exception as e:
        app.logger.exception("Prediction failed")
        return jsonify({"success": False, "error": str(e)}), 503

if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=5000)
