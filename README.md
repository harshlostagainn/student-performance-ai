# Student Performance Prediction (AI + SQL)

This project predicts whether a student is **likely to PASS or AT RISK** based on:
- Attendance (%)
- Internal marks (out of 50)
- Assignment score (out of 50)
- Daily study hours

## Tech Stack
- Python 3
- Scikit-learn (Random Forest Classifier)
- Streamlit (Web UI)
- SQLite (to store predictions)
- Pandas, NumPy, Joblib

## How to Run (Locally)

```bash
# create and activate virtual env (Mac)
python3 -m venv venv
source venv/bin/activate

# install dependencies
pip install -r requirements.txt

# train the model
python3 train_model.py

# run the web app
streamlit run app_streamlit.py
