
import os
import csv
import json
import sqlite3
import threading
from functools import wraps

import numpy as np
import pandas as pd
import joblib

from flask import (
    Flask, render_template, request,
    redirect, url_for, session
)

from werkzeug.security import generate_password_hash, check_password_hash


# --------------------------------------------------
# 1. FLASK APP AND PROJECT PATHS
# --------------------------------------------------

app = Flask(__name__)
app.secret_key = "ai_precision_agriculture_secret_key"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "models")

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

DB_PATH = os.path.join(BASE_DIR, "users.db")
CSV_PATH = os.path.join(DATA_DIR, "agriculture_data.csv")

CROP_MODEL_PATH = os.path.join(MODEL_DIR, "crop_model.pkl")
DISEASE_MODEL_PATH = os.path.join(MODEL_DIR, "disease_model.h5")
DISEASE_CLASSES_PATH = os.path.join(MODEL_DIR, "disease_classes.json")


# --------------------------------------------------
# 2. AI MODEL INITIALIZATION
# --------------------------------------------------

crop_model = None
disease_model = None
disease_classes = []

disease_model_lock = threading.Lock()
disease_prediction_lock = threading.Lock()

# Load crop recommendation model
try:
    if os.path.exists(CROP_MODEL_PATH):
        crop_model = joblib.load(CROP_MODEL_PATH)
        print("Crop recommendation model loaded successfully!")
    else:
        print("Crop model file not found:", CROP_MODEL_PATH)

except Exception as e:
    print("Crop model loading error:", e)


# Load disease model only when required
def get_disease_model():

    global disease_model, disease_classes

    if disease_model is None:

        with disease_model_lock:

            if disease_model is None:

                from tensorflow.keras.models import load_model

                if not os.path.exists(DISEASE_MODEL_PATH):
                    raise Exception("Disease model file not found.")

                if not os.path.exists(DISEASE_CLASSES_PATH):
                    raise Exception("Disease classes file not found.")

                print("Loading plant disease model...")

                model = load_model(
                    DISEASE_MODEL_PATH,
                    compile=False
                )

                with open(DISEASE_CLASSES_PATH, "r") as file:
                    classes = json.load(file)

                disease_model = model
                disease_classes = classes

                print("Plant disease model loaded successfully!")
                print("Disease categories:", disease_classes)

    return disease_model, disease_classes


# --------------------------------------------------
# 3. DATABASE
# --------------------------------------------------

def create_database():

    conn = sqlite3.connect(DB_PATH)

    conn.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            email TEXT UNIQUE NOT NULL,
            password TEXT NOT NULL
        )
    """)

    conn.commit()
    conn.close()

    print("Database created successfully!")


def get_user_columns(conn):

    rows = conn.execute("PRAGMA table_info(users)").fetchall()

    return [row[1] for row in rows]


create_database()


# --------------------------------------------------
# 4. LOGIN PROTECTION
# --------------------------------------------------

def login_required(function):

    @wraps(function)
    def wrapper(*args, **kwargs):

        if "username" not in session:
            return redirect(url_for("login"))

        return function(*args, **kwargs)

    return wrapper


# --------------------------------------------------
# 5. HOME PAGE
# --------------------------------------------------

@app.route("/")
def home():

    return render_template("home.html")


# --------------------------------------------------
# 6. ABOUT PAGE
# --------------------------------------------------

@app.route("/about")
def about():

    return render_template("about.html")


# --------------------------------------------------
# 7. REGISTRATION
# --------------------------------------------------

@app.route("/register", methods=["GET", "POST"])
def register():

    message = ""

    if request.method == "POST":

        username = request.form.get("username", "").strip()
        email = request.form.get("email", "").strip()
        password = request.form.get("password", "")

        if not username or not email or not password:

            message = "Please fill in all fields."

        else:

            conn = sqlite3.connect(DB_PATH)

            try:

                columns = get_user_columns(conn)

                password_column = next(
                    (
                        c for c in [
                            "password",
                            "password_hash",
                            "hashed_password"
                        ]
                        if c in columns
                    ),
                    None
                )

                if "username" not in columns or not password_column:

                    raise Exception(
                        "The existing users table has an unsupported structure."
                    )

                existing = conn.execute(
                    "SELECT username FROM users WHERE username = ?",
                    (username,)
                ).fetchone()

                if existing:

                    message = "Username already exists. Please choose another."

                elif "email" in columns and conn.execute(
                    "SELECT email FROM users WHERE email = ?",
                    (email,)
                ).fetchone():

                    message = "Email already registered."

                else:

                    fields = ["username"]
                    values = [username]

                    if "email" in columns:

                        fields.append("email")
                        values.append(email)

                    fields.append(password_column)
                    values.append(generate_password_hash(password))

                    placeholders = ", ".join(["?"] * len(fields))
                    field_names = ", ".join(fields)

                    conn.execute(
                        f"INSERT INTO users ({field_names}) VALUES ({placeholders})",
                        values
                    )

                    conn.commit()

                    message = "Registration Successful!"

            except Exception as e:

                conn.rollback()

                print("Registration error:", e)

                message = "Registration failed. Please check your details."

            finally:

                conn.close()

    return render_template(
        "register.html",
        message=message
    )


# --------------------------------------------------
# 8. LOGIN
# --------------------------------------------------

@app.route("/login", methods=["GET", "POST"])
def login():

    message = ""

    if request.method == "POST":

        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")

        conn = sqlite3.connect(DB_PATH)

        try:

            columns = get_user_columns(conn)

            password_column = next(
                (
                    c for c in [
                        "password",
                        "password_hash",
                        "hashed_password"
                    ]
                    if c in columns
                ),
                None
            )

            if "username" not in columns or not password_column:

                raise Exception(
                    "The existing users table has an unsupported structure."
                )

            user = conn.execute(
                f"SELECT {password_column} FROM users WHERE username = ?",
                (username,)
            ).fetchone()

            if user:

                saved_password = user[0]

                try:

                    valid_password = check_password_hash(
                        saved_password,
                        password
                    )

                except (ValueError, TypeError):

                    valid_password = saved_password == password

                if valid_password:

                    session["username"] = username

                    return redirect(url_for("dashboard"))

            message = "Invalid username or password."

        except Exception as e:

            print("Login error:", e)

            message = "Login error. Please check the database."

        finally:

            conn.close()

    return render_template(
        "login.html",
        message=message
    )


# --------------------------------------------------
# 9. DASHBOARD
# --------------------------------------------------

@app.route("/dashboard")
@login_required
def dashboard():

    return render_template("dashboard.html")


# --------------------------------------------------
# 10. LOGOUT
# --------------------------------------------------

@app.route("/logout")
def logout():

    session.clear()

    return redirect(url_for("login"))


# --------------------------------------------------
# 11. DATA COLLECTION
# --------------------------------------------------

@app.route("/data_collection", methods=["GET", "POST"])
@login_required
def data_collection():

    message = ""

    if request.method == "POST":

        try:

            data = {
                "nitrogen": float(request.form["nitrogen"]),
                "phosphorus": float(request.form["phosphorus"]),
                "potassium": float(request.form["potassium"]),
                "temperature": float(request.form["temperature"]),
                "humidity": float(request.form["humidity"]),
                "ph": float(request.form["ph"]),
                "rainfall": float(request.form["rainfall"])
            }

            fieldnames = [
                "nitrogen",
                "phosphorus",
                "potassium",
                "temperature",
                "humidity",
                "ph",
                "rainfall"
            ]

            file_exists = (
                os.path.exists(CSV_PATH)
                and os.path.getsize(CSV_PATH) > 0
            )

            with open(CSV_PATH, "a", newline="") as file:

                writer = csv.DictWriter(
                    file,
                    fieldnames=fieldnames
                )

                if not file_exists:
                    writer.writeheader()

                writer.writerow(data)

            message = "Data saved successfully to CSV!"

        except Exception as e:

            print("Data collection error:", e)

            message = "Error saving data: " + str(e)

    return render_template(
        "data_collection.html",
        message=message
    )


# --------------------------------------------------
# 12. CROP PREDICTION FUNCTION
# --------------------------------------------------

def predict_crop(values):

    if crop_model is None:

        raise Exception(
            "Crop model is not loaded. Check crop_model.pkl."
        )

    input_values = [
        values["nitrogen"],
        values["phosphorus"],
        values["potassium"],
        values["temperature"],
        values["humidity"],
        values["ph"],
        values["rainfall"]
    ]

    if hasattr(crop_model, "feature_names_in_"):

        feature_names = list(crop_model.feature_names_in_)

        aliases = {
            "n": values["nitrogen"],
            "nitrogen": values["nitrogen"],
            "p": values["phosphorus"],
            "phosphorus": values["phosphorus"],
            "k": values["potassium"],
            "potassium": values["potassium"],
            "temperature": values["temperature"],
            "humidity": values["humidity"],
            "ph": values["ph"],
            "rainfall": values["rainfall"]
        }

        row = {
            name: aliases[name.lower()]
            for name in feature_names
        }

        input_data = pd.DataFrame([row])

    else:

        input_data = np.array(
            input_values
        ).reshape(1, -1)

    prediction = crop_model.predict(input_data)

    return str(prediction[0])


# --------------------------------------------------
# 13. CROP RECOMMENDATION
# --------------------------------------------------

@app.route("/crop_recommendation", methods=["GET", "POST"])
@login_required
def crop_recommendation():

    message = ""

    if request.method == "POST":

        try:

            values = {
                "nitrogen": float(request.form["nitrogen"]),
                "phosphorus": float(request.form["phosphorus"]),
                "potassium": float(request.form["potassium"]),
                "temperature": float(request.form["temperature"]),
                "humidity": float(request.form["humidity"]),
                "ph": float(request.form["ph"]),
                "rainfall": float(request.form["rainfall"])
            }

            message = "Recommended Crop: " + predict_crop(values)

        except Exception as e:

            print("Crop recommendation error:", e)

            message = "Prediction error: " + str(e)

    return render_template(
        "crop_recommendation.html",
        message=message
    )


# --------------------------------------------------
# 14. FERTILIZER RECOMMENDATION
# --------------------------------------------------

@app.route("/fertilizer_recommendation", methods=["GET", "POST"])
@login_required
def fertilizer_recommendation():

    recommendation = ""

    if request.method == "POST":

        try:

            nitrogen = float(request.form["nitrogen"])
            phosphorus = float(request.form["phosphorus"])
            potassium = float(request.form["potassium"])

            nutrients = {
                "Nitrogen": nitrogen,
                "Phosphorus": phosphorus,
                "Potassium": potassium
            }

            lowest = min(
                nutrients,
                key=nutrients.get
            )

            if lowest == "Nitrogen":

                recommendation = (
                    "Nitrogen is the lowest of the three supplied values. "
                    "Consider a nitrogen-containing fertilizer after checking "
                    "soil-test recommendations."
                )

            elif lowest == "Phosphorus":

                recommendation = (
                    "Phosphorus is the lowest of the three supplied values. "
                    "Consider a phosphorus-containing fertilizer after checking "
                    "soil-test recommendations."
                )

            elif lowest == "Potassium":

                recommendation = (
                    "Potassium is the lowest of the three supplied values. "
                    "Consider a potassium-containing fertilizer after checking "
                    "soil-test recommendations."
                )

            if nitrogen == phosphorus == potassium:

                recommendation = (
                    "The three nutrient values are equal. "
                    "Use a soil test to determine the appropriate fertilizer."
                )

        except Exception as e:

            print("Fertilizer error:", e)

            recommendation = "Please enter valid nutrient values."

    return render_template(
        "fertilizer_recommendation.html",
        recommendation=recommendation
    )


# --------------------------------------------------
# 15. IRRIGATION RECOMMENDATION
# --------------------------------------------------

@app.route("/irrigation_recommendation", methods=["GET", "POST"])
@login_required
def irrigation_recommendation():

    recommendation = ""

    if request.method == "POST":

        try:

            temperature = float(request.form["temperature"])
            humidity = float(request.form["humidity"])
            rainfall = float(request.form["rainfall"])

            if rainfall >= 150:

                recommendation = (
                    "Low irrigation may be required because rainfall is high. "
                    "Check soil moisture before watering."
                )

            elif temperature >= 30 and humidity < 50 and rainfall < 50:

                recommendation = (
                    "High irrigation may be required. "
                    "Check soil moisture and water the crop regularly."
                )

            elif temperature >= 30 or rainfall < 50:

                recommendation = (
                    "Moderate to high irrigation may be needed. "
                    "Check soil moisture before watering."
                )

            else:

                recommendation = (
                    "Moderate irrigation may be sufficient. "
                    "Monitor soil moisture and weather conditions."
                )

        except Exception as e:

            print("Irrigation error:", e)

            recommendation = "Please enter valid values."

    return render_template(
        "irrigation_recommendation.html",
        recommendation=recommendation
    )


# --------------------------------------------------
# 16. AI CROP PREDICTION
# --------------------------------------------------

@app.route("/ai_prediction", methods=["GET", "POST"])
@login_required
def ai_prediction():

    print("ai prediction function called")

    if request.method == "GET":

        return render_template("ai_prediction.html")

    try:

        # 1. Collect agricultural input values
        values = {
            "nitrogen": float(request.form["nitrogen"]),
            "phosphorus": float(request.form["phosphorus"]),
            "potassium": float(request.form["potassium"]),
            "temperature": float(request.form["temperature"]),
            "humidity": float(request.form["humidity"]),
            "ph": float(request.form["ph"]),
            "rainfall": float(request.form["rainfall"])
        }

        # 2. Crop recommendation
        prediction = (
            "Recommended Crop: " + str(predict_crop(values))
        )

        # 3. Fertilizer recommendation
        nutrients = {
            "Nitrogen": values["nitrogen"],
            "Phosphorus": values["phosphorus"],
            "Potassium": values["potassium"]
        }

        lowest = min(
            nutrients,
            key=nutrients.get
        )

        if (
            values["nitrogen"]
            == values["phosphorus"]
            == values["potassium"]
        ):

            fertilizer_recommendation = (
                "Nutrient values are equal. Please use a soil test "
                "to determine the appropriate fertilizer."
            )

        else:

            fertilizer_recommendation = (
                lowest + " is the lowest supplied nutrient. "
                "Check soil-test recommendations before choosing fertilizer."
            )

        # 4. Irrigation recommendation
        temperature = values["temperature"]
        humidity = values["humidity"]
        rainfall = values["rainfall"]

        if rainfall >= 150:

            irrigation_recommendation = (
                "Low irrigation may be required because rainfall is high. "
                "Check soil moisture before watering."
            )

        elif temperature >= 30 and humidity < 50 and rainfall < 50:

            irrigation_recommendation = (
                "High irrigation may be required. "
                "Check soil moisture and water regularly."
            )

        elif temperature >= 30 or rainfall < 50:

            irrigation_recommendation = (
                "Moderate to high irrigation may be needed. "
                "Check soil moisture."
            )

        else:

            irrigation_recommendation = (
                "Moderate irrigation may be sufficient. "
                "Monitor soil moisture and weather conditions."
            )

        # 5. Plant disease detection
        disease_prediction = ""

        uploaded_file = request.files.get("leaf_image")

        try:

            if not uploaded_file or not uploaded_file.filename:

                disease_prediction = "Please upload a leaf image."

            else:

                from PIL import Image

                model, classes = get_disease_model()

                image = Image.open(
                    uploaded_file.stream
                ).convert("RGB")

                image = image.resize((128, 128))

                image_array = np.array(image)

                image_array = np.expand_dims(
                    image_array,
                    axis=0
                )

                with disease_prediction_lock:

                    result = model.predict(
                        image_array,
                        verbose=0
                    )

                predicted_index = int(
                    np.argmax(result[0])
                )

                if predicted_index >= len(classes):

                    disease_prediction = "Disease category not found."

                else:

                    disease_prediction = classes[predicted_index]

        except Exception as e:

            print("Disease prediction error:", e)

            disease_prediction = (
                "Disease prediction error: " + str(e)
            )

        # 6. Display results page
        return render_template(
            "ai_result.html",
            prediction=prediction,
            fertilizer_recommendation=fertilizer_recommendation,
            irrigation_recommendation=irrigation_recommendation,
            disease_prediction=disease_prediction,

            chart_n=values["nitrogen"],
            chart_p=values["phosphorus"],
            chart_k=values["potassium"],
            chart_temperature=values["temperature"],
            chart_humidity=values["humidity"],
            chart_ph=values["ph"],
            chart_rainfall=values["rainfall"]
        )

    except Exception as e:

        print("AI prediction error:", e)

        return render_template(
            "ai_prediction.html",
            error="Prediction error: " + str(e)
        )


# --------------------------------------------------
# 17. PLANT DISEASE DETECTION
# --------------------------------------------------

@app.route("/plant_disease", methods=["GET", "POST"])
@login_required
def plant_disease():

    prediction = ""

    if request.method == "POST":

        uploaded_file = request.files.get("leaf_image")

        if uploaded_file and uploaded_file.filename:

            try:

                from PIL import Image

                model, classes = get_disease_model()

                image = Image.open(
                    uploaded_file.stream
                ).convert("RGB")

                image = image.resize((128, 128))

                image_array = np.array(image)

                image_array = np.expand_dims(
                    image_array,
                    axis=0
                )

                with disease_prediction_lock:

                    result = model.predict(
                        image_array,
                        verbose=0
                    )

                predicted_index = int(
                    np.argmax(result[0])
                )

                if predicted_index >= len(classes):

                    raise Exception("Disease category not found.")

                prediction = classes[predicted_index]

            except Exception as e:

                print("Plant disease prediction error:", e)

                prediction = "Prediction error: " + str(e)

        else:

            prediction = "Please select a leaf image."

    return render_template(
        "plant_disease.html",
        prediction=prediction
    )


# --------------------------------------------------
# 18. RUN FLASK APPLICATION
# --------------------------------------------------

if __name__ == "__main__":

    app.run(debug=True)
