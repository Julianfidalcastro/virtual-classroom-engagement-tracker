import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
import numpy as np

# Load dataset
df = pd.read_csv("engagement_dataset.csv")

# Features only (exclude labels and ID)
X = df[[
    "active_ratio",
    "events_per_min",
    "avg_idle_gap",
    "burstiness",
    "poll_response"
]]

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train Isolation Forest
model = IsolationForest(
    n_estimators=100,
    contamination=0.33,  # roughly 1/3 are fake/passive
    random_state=42
)

model.fit(X_scaled)

# Get anomaly scores
df["anomaly_score"] = model.decision_function(X_scaled)
df["anomaly_label"] = model.predict(X_scaled)

# Convert prediction (-1 = anomaly, 1 = normal)
df["predicted"] = df["anomaly_label"].apply(lambda x: "anomaly" if x == -1 else "normal")

# Save results
df.to_csv("engagement_results.csv", index=False)

print("Model trained and results saved.")