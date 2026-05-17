"""
main.py
=======
AstroHealth AI — Project Entry Point

Quick-start script that orchestrates:
  1. Dataset generation
  2. Preprocessing
  3. Anomaly detection training & evaluation
  4. Predictive model training & evaluation
  5. Alert simulation
  6. Report generation

For the full simulation with more options, use:
  python scripts/run_monitoring_simulation.py --help

For the interactive dashboard, run:
  streamlit run src/dashboard.py

Author  : AstroHealth AI Research Team
License : MIT
"""

from __future__ import annotations

import os
import sys
import argparse

# Ensure src is importable
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(PROJECT_DIR, "src"))


def main(args):
    from src.sensors import generate_full_dataset
    from src.biosignal_preprocessing import build_preprocessing_pipeline, META_COLS
    from src.anomaly_detection import EnsembleAnomalyDetector, ANOMALY_FEATURES
    from src.predictive_model import AstroHealthPredictor
    from src.alert_system import create_alert_engine
    from src.evaluation import (AnomalyEvaluator, PredictiveEvaluator,
                                 plot_biosignal_overview, generate_report)

    import numpy as np
    import pandas as pd

    print("=" * 65)
    print("  🛸  AstroHealth AI — Astronaut Health Monitoring System")
    print("=" * 65)

    DATA_PATH   = os.path.join(PROJECT_DIR, "data", "synthetic_astronaut_data.csv")
    MODEL_DIR   = os.path.join(PROJECT_DIR, "results", "models")
    REPORT_DIR  = os.path.join(PROJECT_DIR, "results", "reports")
    os.makedirs(os.path.join(PROJECT_DIR, "data", "telemetry_data"), exist_ok=True)
    os.makedirs(MODEL_DIR,  exist_ok=True)
    os.makedirs(REPORT_DIR, exist_ok=True)

    # ── 1. Data ──────────────────────────────────────────────────────
    print("\n[1/6] Generating synthetic mission dataset...")
    df = generate_full_dataset(
        mission_duration_hours=args.hours,
        sample_rate_seconds=30,
        anomaly_probability=0.08,
        output_path=DATA_PATH,
        verbose=True,
    )

    # ── 2. Preprocessing ─────────────────────────────────────────────
    print("\n[2/6] Preprocessing biosignal data...")
    pipeline = build_preprocessing_pipeline()
    df_proc  = pipeline.fit_transform(df.copy())
    for col in META_COLS:
        if col in df.columns and col not in df_proc.columns:
            df_proc[col] = df[col].values
    print(f"  Processed: {df_proc.shape}")

    # ── 3. Anomaly Detection ─────────────────────────────────────────
    print("\n[3/6] Training anomaly detection ensemble...")
    detector = EnsembleAnomalyDetector(
        lstm_epochs=args.epochs, feature_cols=ANOMALY_FEATURES)
    detector.fit(df, verbose=0)
    detector.save(os.path.join(MODEL_DIR, "ensemble"))

    pred_df  = detector.predict(df)
    y_true   = df["is_anomaly"].values
    y_pred   = pred_df["ensemble_label"].values
    y_scores = pred_df["ensemble_score"].values

    anom_eval    = AnomalyEvaluator(y_true, y_pred, y_scores, metadata=df)
    anom_metrics = anom_eval.compute_metrics()
    print(f"  ROC-AUC={anom_metrics['roc_auc']:.4f} | "
          f"F1={anom_metrics['f1']:.4f} | "
          f"Recall={anom_metrics['recall']:.4f}")

    # ── 4. Predictive Model ──────────────────────────────────────────
    print("\n[4/6] Training LSTM predictive model...")
    predictor = AstroHealthPredictor(epochs=args.epochs, step=5)
    predictor.fit(df, verbose=0, results_dir=os.path.join(PROJECT_DIR, "results"))
    predictor.save(os.path.join(MODEL_DIR, "predictor"))
    pred_metrics = predictor.evaluate(df)
    for sig, m in pred_metrics.items():
        print(f"  {sig:<25} RMSE={m['RMSE']:.3f}  R²={m['R2']:.3f}")

    # ── 5. Alert System ──────────────────────────────────────────────
    print("\n[5/6] Running alert simulation...")
    engine = create_alert_engine(cooldown_seconds=120)
    engine.process_telemetry_batch(
        df, ai_scores=y_scores,
        anomaly_types=df["anomaly_type"].values)
    engine.print_summary()
    engine.save_log(os.path.join(REPORT_DIR, "alert_log.json"))

    # ── 6. Reports ───────────────────────────────────────────────────
    print("\n[6/6] Generating evaluation reports and visualisations...")
    anom_eval.plot_all(REPORT_DIR)
    if pred_metrics:
        PredictiveEvaluator(pred_metrics).plot_metrics(REPORT_DIR)

    from src.sensors import ASTRONAUT_PROFILES
    for ast in list(ASTRONAUT_PROFILES.keys())[:2]:
        plot_biosignal_overview(df, ast, save_dir=REPORT_DIR)

    generate_report(anom_metrics, pred_metrics, engine.summary(), REPORT_DIR)

    print("\n" + "=" * 65)
    print("  ✅  AstroHealth AI — Simulation complete!")
    print("=" * 65)
    print(f"\n  Results : {REPORT_DIR}")
    print(f"  Models  : {MODEL_DIR}")
    print(f"\n  Launch dashboard:")
    print(f"    streamlit run src/dashboard.py")
    print()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="AstroHealth AI — Quick Start",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--hours",  type=int, default=120,
                        help="Mission duration in hours")
    parser.add_argument("--epochs", type=int, default=20,
                        help="Training epochs for deep learning models")
    main(parser.parse_args())
