from flask import Flask, render_template, request, redirect, url_for, session, flash
import pandas as pd
import joblib
import sqlite3

from werkzeug.security import generate_password_hash, check_password_hash
from functools import wraps

app = Flask(__name__)
app.secret_key = "CAPLS_student_learning_secret_key"


# Load trained ML model
model = joblib.load("logistic_regression_model.pkl")
label_encoder = joblib.load("logistic_regression_labels.pkl")


# Create SQLite database
def create_database():
    conn = sqlite3.connect("capls.db")

    conn.execute("""
        CREATE TABLE IF NOT EXISTS students (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            email TEXT UNIQUE NOT NULL,
            password TEXT NOT NULL
        )
    """)

    conn.commit()
    conn.close()


create_database()


# Login protection
def login_required(function):
    @wraps(function)
    def wrapper(*args, **kwargs):
        if "student_id" not in session:
            flash("Please login first.")
            return redirect(url_for("login"))

        return function(*args, **kwargs)

    return wrapper


# Beautiful home page
@app.route("/")
def home():
    return render_template("home.html")


# Registration
@app.route("/register", methods=["GET", "POST"])
def register():

    if request.method == "POST":

        name = request.form["name"]
        email = request.form["email"].lower().strip()
        password = request.form["password"]
        confirm_password = request.form["confirm_password"]

        if password != confirm_password:
            flash("Passwords do not match!")
            return redirect(url_for("register"))

        if len(password) < 8:
            flash("Password must contain at least 8 characters.")
            return redirect(url_for("register"))

        hashed_password = generate_password_hash(password)

        try:
            conn = sqlite3.connect("capls.db")

            conn.execute(
                "INSERT INTO students (name, email, password) VALUES (?, ?, ?)",
                (name, email, hashed_password)
            )

            conn.commit()
            conn.close()

            flash("Registration successful! Please login.")
            return redirect(url_for("login"))

        except sqlite3.IntegrityError:
            flash("Email already registered!")
            return redirect(url_for("register"))

    return render_template("register.html")


# Login
@app.route("/login", methods=["GET", "POST"])
def login():

    if request.method == "POST":

        email = request.form["email"].lower().strip()
        password = request.form["password"]

        conn = sqlite3.connect("capls.db")
        conn.row_factory = sqlite3.Row

        student = conn.execute(
            "SELECT * FROM students WHERE email = ?",
            (email,)
        ).fetchone()

        conn.close()

        if student and check_password_hash(student["password"], password):

            session.clear()
            session["student_id"] = student["id"]
            session["student_name"] = student["name"]

            return redirect(url_for("dashboard"))

        flash("Invalid email or password!")

    return render_template("login.html")


# Student dashboard
@app.route("/dashboard")
@login_required
def dashboard():
    return render_template(
        "index.html",
        student_name=session.get("student_name")
    )


# Logout
@app.route("/logout")
def logout():

    session.clear()

    flash("You have logged out successfully.")

    return redirect(url_for("home"))


# Quiz page
@app.route("/quiz")
@login_required
def quiz():
    return render_template("quiz.html")


# Machine Learning Prediction
@app.route("/predict", methods=["POST"])
@login_required
def predict():

    try:

        data = {
            "subject": request.form["subject"],
            "previous_score": float(request.form["previous_score"]),
            "attendance_rate": float(request.form["attendance_rate"]),
            "study_time_minutes": float(request.form["study_time_minutes"]),
            "learning_style": request.form["learning_style"],
            "time_of_day": request.form["time_of_day"],
            "internet_quality": request.form["internet_quality"],
            "mood": request.form["mood"],
            "distractions": float(request.form["distractions"]),
            "difficulty_level": request.form["difficulty_level"],
            "content_type": request.form["content_type"],
            "quiz_score": float(request.form["quiz_score"])
        }

        input_data = pd.DataFrame([data])

        predicted_number = int(model.predict(input_data)[0])

        prediction = label_encoder.inverse_transform(
            [predicted_number]
        )[0]

        if prediction == "Excellent":

            content = "Advanced Video Lessons"
            difficulty = "Hard"
            suggestion = "Continue learning with advanced practice."

        elif prediction == "Good":

            content = "Interactive Videos and Notes"
            difficulty = "Medium"
            suggestion = "Practise more questions to improve."

        elif prediction == "Average":

            content = "Simple Videos and Examples"
            difficulty = "Easy"
            suggestion = "Revise important concepts regularly."

        else:

            content = "Basic Tutorials and Notes"
            difficulty = "Easy"
            suggestion = "Start with fundamental concepts and practise slowly."

        return render_template(
            "prediction.html",
            prediction=prediction,
            content=content,
            difficulty=difficulty,
            suggestion=suggestion
        )

    except Exception as e:

        return f"Prediction error: {str(e)}", 400


if __name__ == "__main__":
    app.run(debug=True)