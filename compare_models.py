import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import roc_auc_score
import os

# Load dataset
DATA_PATH = "engagement_dataset.csv"
if not os.path.exists(DATA_PATH):
    print(f"Error: {DATA_PATH} not found.")
    exit(1)

df = pd.read_csv(DATA_PATH)

# Features: Ensure we use the right columns
X = df[["active_ratio", "events_per_min", "avg_idle_gap", "burstiness", "poll_response"]]
# Target: 1 for engaged, 0 for everything else
y = df["true_label"].apply(lambda x: 1 if x == "engaged" else 0)

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Define models
models = {
    "Logistic Regression": LogisticRegression(random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "GBT Classifier": GradientBoostingClassifier(random_state=42)
}

# Evaluate models
auc_scores = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    y_prob = model.predict_proba(X_test)[:, 1]
    auc_scores[name] = roc_auc_score(y_test, y_prob)

# Prepare data for plotting
names = list(auc_scores.keys())
scores = list(auc_scores.values())

# Find the best model to highlight in green
best_model = max(auc_scores, key=auc_scores.get)
colors = ['green' if name == best_model else 'grey' for name in names]

# Create plot similar to the one provided
plt.figure(figsize=(10, 6))
bars = plt.bar(names, scores, color=colors)

# Customizing the plot
plt.title("Model AUC Scores", fontsize=16)
plt.ylabel("AUC", fontsize=14)
plt.xlabel("Model", fontsize=14)
plt.ylim(0, 1.0)
plt.grid(axis='y', linestyle='--', alpha=0.7)

# Add value labels on top of bars
for bar in bars:
    yval = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2, yval + 0.01, f"{yval:.3f}", ha='center', va='bottom', fontsize=12)

# Save the plot
plt.savefig("model_comparison_plot.png", dpi=300, bbox_inches='tight')
print(f"Plot saved as model_comparison_plot.png. Winner: {best_model} ({auc_scores[best_model]:.3f})")

# Print results for confirmation
import json
print(json.dumps(auc_scores, indent=4))
