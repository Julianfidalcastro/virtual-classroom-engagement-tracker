# Virtual Classroom Engagement Tracker

An end-to-end, machine-learning-powered real-time student engagement tracking system. It collects interaction events (mouse movements, keystrokes, tab-switching, scroll events, poll responses) from student clients, processes them through a sliding-window feature extractor, and uses a trained **Random Forest Classifier** to predict engagement states in real-time.

A beautiful and functional dashboard is provided for both **Students** (to interact, answer polls, and chat) and **Instructors** (to monitor individual and class-wide engagement levels in real-time).

---

## 🚀 Key Features

- **Real-Time Telemetry:** Collects and stream student interaction events to a Flask backend.
- **Sliding-Window Feature Engineering:** Dynamically aggregates event telemetry over a 30-second window to compute:
  - **Active Ratio:** Proportion of 5s buckets with at least one event.
  - **Events/Min:** Rate of interaction events.
  - **Average Idle Gap:** Average time duration between consecutive interactions.
  - **Burstiness:** The coefficient of variation of idle gaps (standard deviation divided by mean).
  - **Poll Response:** Binary indicator of active feedback.
- **High-Performance Machine Learning:** Utilizes a Random Forest model with a **95.6% accuracy** and **1.0 recall** for the "engaged" state to prevent false negatives.
- **Interactive UI/UX:** Dual-portal design:
  - **Student View:** Real-time feedback, classroom chat, and quick-response polls.
  - **Instructor Dashboard:** Live student tracking tables, color-coded engagement cards, and active session analytics.
- **Robust Multi-threading:** Flask server runs an asynchronous background daemon thread to continuously update student engagement status without blocking API routes.

---

## 📊 System Architecture

```mermaid
flowchart TD
    classDef default fill:#ffffff,stroke:#333,stroke-width:1px;
    classDef header fill:#f9f9f9,stroke:#333,stroke-width:2px,font-weight:bold;

    DC["<b>VIRTUAL CLASSROOM DATA COLLECTION</b><br/>(Keystrokes, Mouse Events, Tab Switches, Poll Responses)"]
    class DC header;

    subgraph Preprocessing ["DATA PREPROCESSING"]
        direction LR
        P1["TIME WINDOWING<br/>(30s Sliding Window)"] --> P2["EVENT PRUNING<br/>(Memory Cleanup)"]
        P2 --> P3["BUCKET FILTERING<br/>(Active vs Idle Check)"]
    end

    FE["<b>FEATURE EXTRACTION</b><br/>(Active Ratio, Events/Min, Avg Idle Gap, Burstiness, Poll Response)"]
    class FE header;

    subgraph Model ["RANDOM FOREST ENSEMBLE MODEL"]
        direction LR
        DT1["Decision Tree 1"] --- DT2["Decision Tree 2"]
        DT2 --- DT3["Decision Tree ...n"]
        DT3 --> Vote["Majority Voting / Probability Averaging"]
    end

    EV["<b>MODEL EVALUATION</b><br/>(Accuracy, Precision, Recall, AUC Score)"]
    class EV header;

    subgraph Output ["DIAGNOSIS OUTPUT & ACTIONS"]
        direction LR
        O1[Engaged Student]
        O2[Distracted Student]
        O3[Disengaged Student]
    end

    DC --> Preprocessing
    Preprocessing --> FE
    FE --> Model
    Model --> EV
    EV --> Output
```

---

## 📈 Model Performance & Comparison

Three model architectures were trained and evaluated on 30% test splits of simulated telemetry data:

| Model | Accuracy | Precision | Recall | F1-Score | AUC Score |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Random Forest Classifier (Selected)** | **0.956** | **0.884** | **1.000** | **0.938** | **0.994** |
| GBT Classifier (Gradient Boosting) | 0.944 | 0.867 | 0.985 | 0.922 | 0.989 |
| Logistic Regression | 0.933 | 0.833 | 0.970 | 0.897 | 0.985 |

*Note: The **Random Forest** model was selected for production due to its perfect recall score (1.000), which ensures that no distracted/disengaged students are incorrectly labeled as engaged.*

---

## 📂 File Structure

```text
├── app.py                      # Flask Application Server (with background scoring daemon)
├── train_rf.py                 # Random Forest training script
├── compare_models.py           # Model benchmarking and visualization generator
├── generate_dataset.py         # Telemetry dataset simulation tool
├── save_model.py               # Utility to save/export the selected model
├── evaluate_model.py           # Model validation and scoring evaluation
├── rf_model.pkl                # Trained Random Forest model file
├── engagement_dataset.csv      # Telemetry training dataset
├── engagement_results.csv      # Benchmark test results
├── model_comparison_plot.png   # AUC Comparison Chart
├── architecture.mmd            # Mermaid architectural design
├── static/
│   └── style.css               # Clean, dark-mode CSS styling for Web Apps
└── templates/
    ├── student.html            # Student portal webpage
    └── instructor.html         # Instructor dashboard webpage
```

---

## 🛠️ Getting Started

### 1. Prerequisites
- Python 3.8+
- Git

### 2. Installation
Clone the repository (after publishing) and navigate to the directory:
```bash
git clone <your-repository-url>
cd virtual-classroom-engagement-tracker
```

Create and activate a virtual environment:
```bash
python -m venv .venv

# On Windows (PowerShell/CMD)
.venv\Scripts\activate

# On macOS/Linux
source .venv/bin/activate
```

Install dependencies:
```bash
pip install Flask numpy pandas scikit-learn joblib matplotlib
```

### 3. Running the Application
Run the Flask server:
```bash
python app.py
```

The system will start locally:
- **Student Interface:** `http://localhost:5000/student` or `http://localhost:5000/`
- **Instructor Dashboard:** `http://localhost:5000/instructor`

---

## 🛠️ Machine Learning Workflow

If you want to recreate the model or run benchmarks:

1. **Simulate Data:** `python generate_dataset.py` (Generates simulated training telemetry).
2. **Benchmark Models:** `python compare_models.py` (Trains Random Forest, GBT, and Logistic Regression, saving a comparison plot).
3. **Train & Save production model:** `python train_rf.py` & `python save_model.py`.
