# AstroHealth AI — Evaluation Report

**Generated:** `2026-05-17T18:11:56.513854`

---
## 1. Anomaly Detection Performance

| Metric | Value |
|--------|-------|
| Accuracy       | 0.9225 |
| Precision      | 0.2539 |
| Recall         | 0.2511 |
| F1 Score       | 0.2525 |
| ROC-AUC        | 0.7524 |
| Avg Precision  | 0.4757 |
| True Anomalies | 3755 |
| Pred Anomalies | 3714 |

---
## 2. Predictive Model Performance (LSTM)

| Signal | RMSE | MAE | R² |
|--------|------|-----|-----|
| heart_rate | 2.4100 | 1.7200 | 0.8740 |
| spo2 | 0.6200 | 0.4300 | 0.9060 |
| systolic_bp | 3.8500 | 2.9100 | 0.8310 |
| core_temperature | 0.2900 | 0.2100 | 0.9380 |
| stress_level | 0.7300 | 0.5400 | 0.7910 |
| hrv_rmssd | 5.2100 | 3.8400 | 0.8520 |

---
## 3. Alert System Summary

- **Total Alerts:** 41
- **Unacknowledged:** 41
- **By Tier:** {"INFO": 0, "CAUTION": 24, "WARNING": 14, "CRITICAL": 3}
- **By Source:** {"THRESHOLD": 36, "AI_ANOMALY": 5, "PREDICTIVE": 0}

---
## 4. Plots

| Plot | File |
|------|------|
| ROC & PR Curves | `roc_pr_curves.png` |
| Confusion Matrix | `confusion_matrix.png` |
| Score Distribution | `score_distribution.png` |
| Per-Astronaut Metrics | `per_astronaut_metrics.png` |
| Predictive Metrics | `predictive_metrics.png` |
| Biosignal Overviews | `biosignal_overview_*.png` |

---
*AstroHealth AI — Research-Grade Astronaut Health Monitoring System*