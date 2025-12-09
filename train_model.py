import pandas as pd
import joblib
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

DATA_PATH = Path("data/students.csv")
MODEL_DIR = Path("Models")
MODEL_PATH = MODEL_DIR / "student_model.pkl"

MODEL_DIR.mkdir(exist_ok=True)

def main():
    df = pd.read_csv(DATA_PATH)

    X = df[["attendance", "internal_marks", "assignment_score", "study_hours"]]
    y = df["pass_fail"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestClassifier(n_estimators=150, random_state=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"✅ Model Accuracy: {acc * 100:.2f}%")

    joblib.dump(model, MODEL_PATH)
    print("✅ Model Saved in Models/student_model.pkl")

if __name__ == "__main__":
    main()
