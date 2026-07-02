import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from sklearn.preprocessing import StandardScaler

# Load dataset
df = pd.read_csv("engagement_dataset.csv")

X = df[[
    "active_ratio",
    "events_per_min",
    "avg_idle_gap",
    "burstiness",
    "poll_response"
]]

y = df["true_label"]

# Train test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# Train model
model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)
probs = model.predict_proba(X_test)
engaged_index = list(model.classes_).index("engaged")
engagement_score = probs[:, engaged_index] * 100
print(classification_report(y_test, y_pred))