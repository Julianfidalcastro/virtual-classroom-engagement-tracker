import pandas as pd
import numpy as np
import random

np.random.seed(42)
random.seed(42)

students = 300

data = []

for student_id in range(students):
    
    profile = random.choice(["engaged", "passive", "fake"])
    
    session_time = 60  # minutes
    
    if profile == "engaged":
        active_ratio = np.random.normal(0.7, 0.15)
        events_per_min = np.random.normal(5, 1.5)
        avg_idle_gap = np.random.normal(40, 20)
        poll_response = np.random.choice([0,1], p=[0.3,0.7])

    elif profile == "passive":
        active_ratio = np.random.normal(0.45, 0.15)
        events_per_min = np.random.normal(2.5, 1)
        avg_idle_gap = np.random.normal(120, 50)
        poll_response = np.random.choice([0,1], p=[0.6,0.4])

    else:  # fake
        active_ratio = np.random.normal(0.2, 0.1)
        events_per_min = np.random.normal(1, 0.8)
        avg_idle_gap = np.random.normal(300, 100)
        poll_response = 0

    # Clip to valid ranges
    active_ratio = np.clip(active_ratio, 0, 1)
    events_per_min = max(0, events_per_min)
    avg_idle_gap = max(0, avg_idle_gap)
    
    burstiness = np.random.uniform(0.7,1.0) if profile=="fake" else np.random.uniform(0.1,0.6)
    
    data.append([
        student_id,
        active_ratio,
        events_per_min,
        avg_idle_gap,
        burstiness,
        poll_response,
        profile
    ])

df = pd.DataFrame(data, columns=[
    "student_id",
    "active_ratio",
    "events_per_min",
    "avg_idle_gap",
    "burstiness",
    "poll_response",
    "true_label"
])

df.to_csv("engagement_dataset.csv", index=False)

print("Dataset created successfully.")