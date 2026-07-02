# Comparative Analysis: Student Engagement Prediction Models

## Overview
This report provides a technical comparison of three machine learning architectures evaluated for the Virtual Classroom Engagement Tracker. The goal is to identify the most robust model for classifying student engagement based on behavioral features like activity ratio, event frequency, and poll responsiveness.

## Performance Metrics Summary
The following table summarizes the performance of each model on the test dataset (30% split).

| Model | Accuracy | Precision | Recall | F1-Score | AUC Score |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Random Forest** | **0.956** | **0.884** | **1.000** | **0.938** | **0.994** |
| GBT Classifier | 0.944 | 0.867 | 0.985 | 0.922 | 0.989 |
| Logistic Regression | 0.933 | 0.833 | 0.970 | 0.897 | 0.985 |

## Visual Comparison
The chart below illustrates the Area Under the Curve (AUC) for each model, highlighting the superior predictive power of the Random Forest Classifier.

![Model AUC Comparison](file:///c:/design%20project/model_comparison_plot.png)

## Model Breakdown

### 1. Random Forest Classifier (Selected)
> [!TIP]
> **Why it's our choice:** Random Forest demonstrated the highest stability and best overall performance across all metrics, particularly in **Recall (1.000)**, ensuring no engaged students are missed.

- **Strengths:** Handles non-linear relationships exceptionally well and is resistant to overfitting due to its ensemble nature.
- **Suitability:** Ideal for the diverse behavioral patterns seen in a classroom setting where multiple features interact in complex ways.

### 2. GBT Classifier (Gradient Boosting)
- **Strengths:** Often the most accurate on structured data; very capable at capturing subtle patterns.
- **Weaknesses:** Slightly lower AUC than Random Forest in this specific dataset; can be more sensitive to noise.

### 3. Logistic Regression
- **Strengths:** High interpretability and low computational cost.
- **Weaknesses:** Assumes linear relationships between features, which may not capture the "bursty" nature of student interactions as effectively as tree-based models.

## Conclusion & Recommendation
Based on the empirical results, the **Random Forest Classifier** is the optimal choice for the engagement tracker. It provides near-perfect classification for the current dataset while maintaining the robustness needed for real-time monitoring.
