from pathlib import Path
from datetime import datetime
import sqlite3

import joblib
import numpy as np
import pandas as pd
import streamlit as st

# --- Paths ---
MODEL_PATH = Path("Models/student_model.pkl")
DB_PATH = Path("student_predictions.db")


@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Model file not found. Run train_model.py first to create the model."
        )
    model = joblib.load(MODEL_PATH)
    return model


def init_db():
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT,
            attendance REAL,
            internal_marks REAL,
            assignment_score REAL,
            study_hours REAL,
            predicted_label INTEGER,
            predicted_text TEXT,
            created_at TEXT
        )
        """
    )
    conn.commit()
    return conn


def save_prediction(conn, row):
    cur = conn.cursor()
    cur.execute(
        """
        INSERT INTO predictions (
            name, attendance, internal_marks,
            assignment_score, study_hours,
            predicted_label, predicted_text, created_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        row,
    )
    conn.commit()


def main():
    st.title("🎓 Student Performance Prediction (AI + SQL)")
    st.write(
        "Enter student details below. The model will predict whether the student is "
        "**likely to PASS** or is **AT RISK** based on attendance, marks and study hours."
    )

    # --- Inputs ---
    name = st.text_input("Student Name (optional)", "")

    col1, col2 = st.columns(2)

    with col1:
        attendance = st.slider("Attendance (%)", 0, 100, 75)
        study_hours = st.slider(
            "Daily Study Hours", 0.0, 10.0, 2.0, step=0.5
        )

    with col2:
        internal_marks = st.slider(
            "Internal Marks (out of 50)", 0, 50, 30
        )
        assignment_score = st.slider(
            "Assignment Score (out of 50)", 0, 50, 35
        )

    if st.button("📊 Predict Performance"):
        model = load_model()

        features = np.array(
            [[attendance, internal_marks, assignment_score, study_hours]]
        )

        pred = int(model.predict(features)[0])

        if pred == 1:
            label_text = "PASS ✅"
            color = "green"
        else:
            label_text = "AT RISK ❌"
            color = "red"

        st.markdown(
            f"### Prediction: <span style='color:{color}'>{label_text}</span>",
            unsafe_allow_html=True,
        )

        st.write("**Input Summary:**")
        st.json(
            {
                "name": name or "(not provided)",
                "attendance": attendance,
                "internal_marks": internal_marks,
                "assignment_score": assignment_score,
                "study_hours": study_hours,
            }
        )

        conn = init_db()
        save_prediction(
            conn,
            (
                name,
                float(attendance),
                float(internal_marks),
                float(assignment_score),
                float(study_hours),
                pred,
                label_text,
                datetime.now().isoformat(timespec="seconds"),
            ),
        )
        st.success("Prediction saved to SQLite database (student_predictions.db).")

    st.markdown("---")
    st.subheader("📚 Recent Predictions (from SQL Database)")
    if st.button("Load last 10 records"):
        conn = init_db()
        df = pd.read_sql_query(
            "SELECT * FROM predictions ORDER BY id DESC LIMIT 10", conn
        )
        if df.empty:
            st.info("No records found yet.")
        else:
            st.dataframe(df)


if __name__ == "__main__":
    main()
