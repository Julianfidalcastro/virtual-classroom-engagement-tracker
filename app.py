"""
app.py — Flask backend for the Virtual Classroom Engagement Tracker
"""

import time
import threading
import numpy as np
import joblib
from collections import defaultdict
from flask import Flask, request, jsonify, render_template

# ─── App & Model Setup ────────────────────────────────────────────────────────

app = Flask(__name__)

MODEL_PATH = "rf_model.pkl"
model = joblib.load(MODEL_PATH)
ENGAGED_IDX = list(model.classes_).index("engaged")
print(f"✅ Loaded model. Classes: {list(model.classes_)}, engaged index: {ENGAGED_IDX}")

# ─── In-Memory Storage ────────────────────────────────────────────────────────

# {student_id: {"events": [timestamp, ...], "poll_responded": bool}}
session_data = defaultdict(lambda: {"events": [], "poll_responded": False})

# {student_id: {"score": float, "label": str, "last_updated": float}}
engagement_scores = defaultdict(lambda: {"score": 0.0, "label": "unknown", "last_updated": 0})

data_lock = threading.Lock()

# ─── Feature Computation ──────────────────────────────────────────────────────

WINDOW_SECONDS = 30
BUCKET_SIZE = 5  # seconds


def compute_features(events: list, poll_responded: bool) -> list:
    """
    Compute the 5 engagement features from a list of event timestamps.
    Returns [active_ratio, events_per_min, avg_idle_gap, burstiness, poll_response]
    """
    now = time.time()
    window_start = now - WINDOW_SECONDS

    # Filter events within the current window
    recent = [t for t in events if t >= window_start]

    n = len(recent)

    # ── active_ratio ──────────────────────────────────────────────────────────
    # Fraction of 5s buckets within the 30s window that had at least one event
    num_buckets = WINDOW_SECONDS // BUCKET_SIZE  # = 6
    active_buckets = 0
    for i in range(num_buckets):
        bucket_start = window_start + i * BUCKET_SIZE
        bucket_end = bucket_start + BUCKET_SIZE
        if any(bucket_start <= t < bucket_end for t in recent):
            active_buckets += 1
    active_ratio = active_buckets / num_buckets if num_buckets > 0 else 0.0

    # ── events_per_min ────────────────────────────────────────────────────────
    events_per_min = (n / WINDOW_SECONDS) * 60

    # ── avg_idle_gap & burstiness ─────────────────────────────────────────────
    if n >= 2:
        sorted_events = sorted(recent)
        gaps = np.diff(sorted_events)
        avg_idle_gap = float(np.mean(gaps))
        burstiness = float(np.std(gaps) / np.mean(gaps)) if np.mean(gaps) > 0 else 0.0
    else:
        # No events → max idle gap, zero burstiness
        avg_idle_gap = float(WINDOW_SECONDS)
        burstiness = 0.0

    # ── poll_response ─────────────────────────────────────────────────────────
    poll_response = 1.0 if poll_responded else 0.0

    return [active_ratio, events_per_min, avg_idle_gap, burstiness, poll_response]


# ─── Background Scoring Thread ────────────────────────────────────────────────

def scoring_loop():
    """Every 30 seconds, compute features and predict engagement for all students."""
    while True:
        time.sleep(WINDOW_SECONDS)
        with data_lock:
            student_ids = list(session_data.keys())

        for sid in student_ids:
            with data_lock:
                events = list(session_data[sid]["events"])
                poll = session_data[sid]["poll_responded"]
                # Reset poll flag after each window
                session_data[sid]["poll_responded"] = False
                # Prune old events (keep only last 60s for memory efficiency)
                cutoff = time.time() - 60
                session_data[sid]["events"] = [e for e in events if e >= cutoff]

            features = compute_features(events, poll)
            X = np.array(features).reshape(1, -1)
            proba = model.predict_proba(X)[0]
            
            # The raw probability from the RF model might be too conservative.
            # We apply a slight multiplier and bonus to make reaching 75 easier for active users.
            raw_score = float(proba[ENGAGED_IDX]) * 100
            
            # If they have ANY activity (active_ratio > 0), give them a base boost of 15 points
            # and scale up the rest of the score by 1.2x to make reaching 75+ easier.
            if features[0] > 0 or features[4] > 0:  # If active_ratio > 0 or poll answered
                score = (raw_score * 1.2) + 15
            else:
                score = raw_score
                
            score = round(min(100.0, score), 1)  # Cap at 100

            if score >= 75:
                label = "engaged"
            elif score >= 40:
                label = "distracted"
            else:
                label = "disengaged"

            with data_lock:
                engagement_scores[sid] = {
                    "score": score,
                    "label": label,
                    "last_updated": time.time()
                }

            print(f"[{time.strftime('%H:%M:%S')}] {sid}: score={score:.1f} ({label})")


# Start background thread
scorer_thread = threading.Thread(target=scoring_loop, daemon=True)
scorer_thread.start()


# ─── API Routes ───────────────────────────────────────────────────────────────

# Global chat history: list of {"student_id": ..., "message": ..., "timestamp": ...}
global_chats = []

@app.route("/api/chat", methods=["POST"])
def send_chat():
    """Receive a chat message and store it globally."""
    data = request.get_json(force=True)
    student_id = data.get("student_id", "unknown")
    message = data.get("message", "").strip()
    
    if message:
        with data_lock:
            global_chats.append({
                "student_id": student_id,
                "message": message,
                "timestamp": time.time()
            })
            # Keep only the last 100 messages to save memory
            if len(global_chats) > 100:
                global_chats.pop(0)
                
    return jsonify({"status": "ok"})


@app.route("/api/chat", methods=["GET"])
def get_chats():
    """Return the recent chat history."""
    with data_lock:
        chats = list(global_chats)
    return jsonify({"chats": chats})


@app.route("/api/event", methods=["POST"])
def receive_event():
    """Accept student interaction events."""
    data = request.get_json(force=True)
    student_id = data.get("student_id", "unknown")
    timestamp = data.get("timestamp", time.time())

    with data_lock:
        session_data[student_id]["events"].append(float(timestamp))

    return jsonify({"status": "ok"})


@app.route("/api/poll", methods=["POST"])
def receive_poll():
    """Mark a poll response for a student."""
    data = request.get_json(force=True)
    student_id = data.get("student_id", "unknown")

    with data_lock:
        session_data[student_id]["poll_responded"] = True

    return jsonify({"status": "ok", "message": "Poll response recorded"})


@app.route("/api/engagement", methods=["GET"])
def get_engagement():
    """Return engagement scores for all students, or a specific one."""
    student_id = request.args.get("student_id")

    with data_lock:
        if student_id:
            score_data = dict(engagement_scores.get(student_id, {"score": 0.0, "label": "unknown", "last_updated": 0}))
            return jsonify({student_id: score_data})
        else:
            # Return all students
            all_scores = {k: dict(v) for k, v in engagement_scores.items()}
            return jsonify(all_scores)


@app.route("/api/students", methods=["GET"])
def get_students():
    """Return list of currently tracked students."""
    with data_lock:
        students = list(session_data.keys())
    return jsonify({"students": students})


# ─── Page Routes ─────────────────────────────────────────────────────────────

@app.route("/")
@app.route("/student")
def student_page():
    return render_template("student.html")


@app.route("/instructor")
def instructor_page():
    return render_template("instructor.html")


# ─── Entry Point ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("🚀 Starting Virtual Classroom server at http://localhost:5000")
    print("   Student  → http://localhost:5000/student")
    print("   Instructor → http://localhost:5000/instructor")
    app.run(debug=False, host="0.0.0.0", port=5000)
