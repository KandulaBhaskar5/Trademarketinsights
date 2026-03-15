import os
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

from flask import Flask, request, jsonify
from flask_cors import CORS
from pymongo import MongoClient
import uuid
import numpy as np
import secrets
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from werkzeug.security import generate_password_hash, check_password_hash
from functools import wraps
from dotenv import load_dotenv
import yfinance as yf

# ======================
# App Setup
# ======================
load_dotenv()
app = Flask(__name__)
CORS(app)

# ======================
# MongoDB Configuration
# ======================
mongo_uri = os.environ.get("MONGO_URI")
client = MongoClient(mongo_uri)
db = client["stock_forecast_db"]
users_collection = db["users"]

# ======================
# Token Middleware
# ======================
def token_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        token = request.headers.get("Authorization")

        if not token or len(token) != 64:
            return jsonify({"error": "Invalid or missing token"}), 401

        return f(*args, **kwargs)
    return decorated

# ======================
# Helpers
# ======================
def get_user_by_email(email):
    return users_collection.find_one({"email": email})

# ======================
# Auth Routes
# ======================
@app.route("/api/signup", methods=["POST"])
def signup():
    data = request.get_json(silent=True) or {}

    if not all(k in data for k in ("name", "phone", "email", "password")):
        return jsonify({"error": "All fields required"}), 400

    if get_user_by_email(data["email"].lower()):
        return jsonify({"error": "Email already exists"}), 409

    users_collection.insert_one({
        "name": data["name"],
        "phone": data["phone"],
        "email": data["email"].lower(),
        "password_hash": generate_password_hash(data["password"])
    })

    return jsonify({"success": True}), 201


@app.route("/api/login", methods=["POST"])
def login():
    data = request.get_json(silent=True) or {}
    user = get_user_by_email(data.get("email", "").lower())

    if user and check_password_hash(user["password_hash"], data.get("password", "")):
        return jsonify({
            "success": True,
            "name": user["name"],
            "token": secrets.token_hex(32)
        })

    return jsonify({"error": "Invalid credentials"}), 401

# ======================
# Yahoo Finance Fetch (SAFE)
# ======================
def fetch_stock_data(symbol):
    symbol = symbol.strip().upper()

    df = yf.download(
        symbol,
        period="5y",          # ✅ stable method
        interval="1d",
        auto_adjust=True,
        progress=False,
        threads=False
    )

    if df is None or df.empty:
        return None

    df.reset_index(inplace=True)
    return df[['Close']]

# ======================
# Prediction Route (NO 500 GUARANTEED)
# ======================
@app.route("/predict", methods=["POST"])
@token_required
def predict():
    try:
        data = request.get_json(silent=True) or {}
        company = data.get("company", "").strip().upper()

        if not company:
            return jsonify({"error": "Company symbol required"}), 400

        df = fetch_stock_data(company)

        if df is None:
            return jsonify({
                "error": "Stock data unavailable. Please try again later."
            }), 400

        if len(df) < 120:
            return jsonify({
                "error": "Not enough historical data for prediction"
            }), 400

        # -------------------------
        # ML PIPELINE
        # -------------------------
        close_prices = df[['Close']].values

        scaler = MinMaxScaler(feature_range=(0, 1))
        scaled_data = scaler.fit_transform(close_prices)

        def create_dataset(data, step=60):
            X, y = [], []
            for i in range(len(data) - step):
                X.append(data[i:i+step, 0])
                y.append(data[i+step, 0])
            return np.array(X), np.array(y)

        X, y = create_dataset(scaled_data)

        if len(X) == 0:
            return jsonify({"error": "Insufficient data after preprocessing"}), 400

        X = X.reshape(X.shape[0], X.shape[1], 1)

        model = Sequential([
            LSTM(50, return_sequences=True, input_shape=(X.shape[1], 1)),
            LSTM(50),
            Dense(1)
        ])

        model.compile(optimizer="adam", loss="mean_squared_error")
        model.fit(X, y, epochs=3, batch_size=64, verbose=0)

        # Forecast next 30 days
        temp_input = list(scaled_data[-60:])
        forecast = []

        for _ in range(30):
            x_input = np.array(temp_input[-60:]).reshape(1, 60, 1)
            yhat = model.predict(x_input, verbose=0)
            temp_input.append(yhat[0])
            forecast.append(yhat[0])

        forecast = scaler.inverse_transform(forecast).flatten().tolist()

        # Plot
        os.makedirs("static", exist_ok=True)
        plot_path = f"static/forecast_{uuid.uuid4().hex}.png"

        plt.figure(figsize=(10, 4))
        plt.plot(forecast)
        plt.title(f"{company} - 30 Day Forecast")
        plt.xlabel("Day")
        plt.ylabel("Price")
        plt.tight_layout()
        plt.savefig(plot_path)
        plt.close()

        return jsonify({
            "forecast": [round(v, 2) for v in forecast],
            "forecast_plot": plot_path
        })

    except Exception as e:
        print("❌ FINAL ERROR:", repr(e))
        return jsonify({
            "error": "Prediction failed due to internal processing issue."
        }), 400

# ======================
# Run App
# ======================
if __name__ == "__main__":
    app.run(port=5001)
