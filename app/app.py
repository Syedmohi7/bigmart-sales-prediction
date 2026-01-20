from flask import Flask, render_template, request
import pickle
import os
import numpy as np

# =========================
# FLASK APP
# =========================
app = Flask(__name__)

# =========================
# BASE DIRECTORY
# =========================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# =========================
# LOAD MODEL
# =========================
MODEL_PATH = os.path.join(BASE_DIR, "model", "model.pkl")
ENCODER_PATH = os.path.join(BASE_DIR, "model", "encoders.pkl")

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError("model.pkl not found. Train the model first.")

if not os.path.exists(ENCODER_PATH):
    raise FileNotFoundError("encoders.pkl not found. Train the model first.")

with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

with open(ENCODER_PATH, "rb") as f:
    encoders = pickle.load(f)

# =========================
# ROUTES
# =========================
@app.route("/", methods=["GET"])
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        # ---------- GET FORM DATA ----------
        item_mrp = float(request.form.get("item_mrp"))
        fat_content = request.form.get("fat_content")
        item_type = request.form.get("item_type")
        outlet_location = request.form.get("outlet_location")

        # ---------- ENCODE ----------
        fat_encoded = encoders["Item_Fat_Content"].transform([fat_content])[0]
        item_type_encoded = encoders["Item_Type"].transform([item_type])[0]
        outlet_location_encoded = encoders["Outlet_Location_Type"].transform([outlet_location])[0]

        # ---------- DEFAULT / FIXED VALUES ----------
        item_visibility = 0.05
        outlet_type = 1   # Supermarket Type1
        outlet_age = 15

        # ---------- FEATURE ORDER (VERY IMPORTANT) ----------
        features = np.array([[
            fat_encoded,
            item_visibility,
            item_type_encoded,
            item_mrp,
            outlet_location_encoded,
            outlet_type,
            outlet_age
        ]])

        prediction = model.predict(features)[0]
        prediction = round(prediction, 2)

        return render_template(
            "index.html",
            prediction_text=f"Predicted Sales: ₹ {prediction}"
        )

    except Exception as e:
        # SAFETY NET
        return render_template(
            "index.html",
            prediction_text=f"Error: {str(e)}"
        )

# =========================
# RUN
# =========================
if __name__ == "__main__":
    app.run(debug=True)
