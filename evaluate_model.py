import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

# Load results
df = pd.read_csv("engagement_results.csv")

# Convert true labels to anomaly format
# Assume fake students are anomalies
df["true_binary"] = df["true_label"].apply(lambda x: -1 if x != "engaged" else 1)

# Compare model prediction with true label
y_true = df["true_binary"]
y_pred = df["anomaly_label"]

print("Confusion Matrix:")
print(confusion_matrix(y_true, y_pred))

print("\nClassification Report:")
print(classification_report(y_true, y_pred))

# Optional: visualize
cm = confusion_matrix(y_true, y_pred)
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()