"""
save_model.py
One-time script to train the Random Forest model and save it as rf_model.pkl
Run this BEFORE starting app.py
"""

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import joblib

# Load dataset
df = pd.read_csv("engagement_dataset.csv")

FEATURES = [
    "active_ratio",
    "events_per_min",
    "avg_idle_gap",
    "burstiness",
    "poll_response"
]

X = df[FEATURES]
y = df["true_label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X_train, y_train)

joblib.dump(model, "rf_model.pkl")
print("✅ Model saved as rf_model.pkl")
print(f"   Classes: {list(model.classes_)}")
print(f"   Features: {FEATURES}")
