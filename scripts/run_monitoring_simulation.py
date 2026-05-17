"""
run_monitoring_simulation.py
============================
AstroHealth AI — Full Multi-Astronaut Monitoring Simulation

End-to-end orchestration script:
  1. Generate synthetic mission telemetry (or load existing)
  2. Preprocess biosignal data
  3. Train / load anomaly detection ensemble
  4. Train / load LSTM predictive model
  5. Run real-time simulation loop with alert generation
  6. Evaluate performance against ground-truth labels
  7. Save all results, models, and reports

Usage:
  python scripts/run_monitoring_simulation.py
  python scripts/run_monitoring_simulation.py --hours 48 --skip-train

Author  : AstroHealth AI Research Team
License : MIT
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from datetime import datetime

import numpy as np
import pandas as pd

# Ensure project root is importable
SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, os.path.join(PROJECT_DIR, "src"))

from sensors              import generate_full_dataset, ASTRONAUT_PROFILES
from biosignal_preprocessing import build_preprocessing_pipeline, BIOSIGNAL_COLS, META_COLS
from anomaly_detection    import EnsembleAnomalyDetector, ANOMALY_FEATURES
from predictive_model     import AstroHealthPredictor, FORECAST_TARGETS
from alert_system         import create_alert_engine, AlertTier
from evaluation           import (AnomalyEvaluator, PredictiveEvaluator,
                                  plot_biosignal_overview, generate_report)


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

DATA_PATH      = os.path.join(PROJECT_DIR, "data", "synthetic_astronaut_data.csv")
TELEMETRY_DIR  = os.path.join(PROJECT_DIR, "data", "telemetry_data")
MODEL_DIR      = os.path.join(PROJECT_DIR, "results", "models")
REPORT_DIR     = os.path.join(PROJECT_DIR, "results", "reports")
ALERT_LOG_PATH = os.path.join(REPORT_DIR, "alert_log.json")


# ---------------------------------------------------------------------------
# Banner
# ---------------------------------------------------------------------------

BANNER = r"""
 █████╗ ███████╗████████╗██████╗  ██████╗
██╔══██╗██╔════╝╚══██╔══╝██╔══██╗██╔═══██╗
███████║███████╗   ██║   ██████╔╝██║   ██║
██╔══██║╚════██║   ██║   ██╔══██╗██║   ██║
██║  ██║███████║   ██║   ██║  ██║╚██████╔╝
╚═╝  ╚═╝╚══════╝   ╚═╝   ╚═╝  ╚═╝ ╚═════╝
██╗  ██╗███████╗ █████╗ ██╗  ████████╗██╗  ██╗
██║  ██║██╔════╝██╔══██╗██║  ╚══██╔══╝██║  ██║
███████║█████╗  ███████║██║     ██║   ███████║
██╔══██║██╔══╝  ██╔══██║██║     ██║   ██╔══██║
██║  ██║███████╗██║  ██║███████╗██║   ██║  ██║
╚═╝  ╚═╝╚══════╝╚═╝  ╚═╝╚══════╝╚═╝   ╚═╝  ╚═╝
    Astronaut Health Monitoring & Alert System
    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""


# ---------------------------------------------------------------------------
# Step helpers
# ---------------------------------------------------------------------------

def _step(n: int, title: str) -> None:
    print(f"\n{'─'*60}")
    print(f"  STEP {n}: {title}")
    print(f"{'─'*60}")


def _ok(msg: str) -> None:
    print(f"  ✓  {msg}")


def _info(msg: str) -> None:
    print(f"  →  {msg}")


# ---------------------------------------------------------------------------
# Main simulation
# ---------------------------------------------------------------------------

def run_simulation(args: argparse.Namespace) -> None:
    t0 = time.time()
    print(BANNER)
    print(f"  Mission Duration  : {args.hours} hours")
    print(f"  Sample Rate       : {args.rate} seconds")
    print(f"  Anomaly Prob      : {args.anomaly_prob}")
    print(f"  Skip Training     : {args.skip_train}")
    print(f"  Timestamp         : {datetime.utcnow().isoformat()}")

    os.makedirs(os.path.join(PROJECT_DIR, "data"), exist_ok=True)
    os.makedirs(TELEMETRY_DIR, exist_ok=True)
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(REPORT_DIR, exist_ok=True)

    # ------------------------------------------------------------------
    _step(1, "SYNTHETIC DATASET GENERATION")
    if os.path.exists(DATA_PATH) and args.skip_train:
        _info(f"Loading existing dataset from {DATA_PATH}")
        df_raw = pd.read_csv(DATA_PATH, parse_dates=["timestamp"])
    else:
        _info(f"Generating {args.hours}h × 5 astronaut telemetry...")
        df_raw = generate_full_dataset(
            mission_duration_hours=args.hours,
            sample_rate_seconds=args.rate,
            anomaly_probability=args.anomaly_prob,
            output_path=DATA_PATH,
            verbose=True,
        )
        # Save per-astronaut telemetry CSVs
        for ast in df_raw["astronaut_id"].unique():
            sub = df_raw[df_raw["astronaut_id"] == ast]
            sub.to_csv(os.path.join(TELEMETRY_DIR, f"{ast}.csv"), index=False)

    _ok(f"Dataset loaded: {df_raw.shape[0]:,} rows × {df_raw.shape[1]} cols")
    _ok(f"Anomaly rate  : {100*df_raw['is_anomaly'].mean():.2f}%")
    _ok(f"Anomaly types : {df_raw[df_raw['is_anomaly']==1]['anomaly_type'].value_counts().to_dict()}")

    # ------------------------------------------------------------------
    _step(2, "BIOSIGNAL PREPROCESSING")
    pipeline = build_preprocessing_pipeline(
        filter_signals=True,
        extract_features=True,
        scale=True,
        scaler_method="standard",
    )
    _info("Fitting preprocessing pipeline...")
    df_proc = pipeline.fit_transform(df_raw.copy())

    # Re-attach meta columns that might be lost
    for col in META_COLS:
        if col in df_raw.columns and col not in df_proc.columns:
            df_proc[col] = df_raw[col].values

    _ok(f"Processed shape : {df_proc.shape}")
    _ok(f"Feature columns : {sum(1 for c in df_proc.columns if c not in META_COLS)}")

    # ------------------------------------------------------------------
    _step(3, "ANOMALY DETECTION — ENSEMBLE TRAINING")
    detector = EnsembleAnomalyDetector(
        if_contamination=args.anomaly_prob,
        svm_nu=args.anomaly_prob,
        lstm_window=30,
        lstm_epochs=args.epochs,
        feature_cols=ANOMALY_FEATURES,
    )
    if args.skip_train and os.path.exists(os.path.join(MODEL_DIR, "ensemble")):
        _info("Loading existing ensemble model...")
        detector = EnsembleAnomalyDetector.load(os.path.join(MODEL_DIR, "ensemble"))
    else:
        _info("Training ensemble anomaly detector...")
        detector.fit(df_raw, verbose=0)
        detector.save(os.path.join(MODEL_DIR, "ensemble"))

    _ok("Ensemble detector ready")

    # ------------------------------------------------------------------
    _step(4, "LSTM PREDICTIVE MODEL TRAINING")
    predictor = AstroHealthPredictor(
        window_size=args.window,
        horizon=args.horizon,
        epochs=args.epochs,
        step=3,
    )
    if args.skip_train and os.path.exists(os.path.join(MODEL_DIR, "predictor")):
        _info("Loading existing predictor model...")
        predictor = AstroHealthPredictor.load(os.path.join(MODEL_DIR, "predictor"))
    else:
        _info("Training LSTM predictor...")
        predictor.fit(df_raw, verbose=0, results_dir=os.path.join(PROJECT_DIR, "results"))
        predictor.save(os.path.join(MODEL_DIR, "predictor"))

    _ok("LSTM predictor ready")

    # ------------------------------------------------------------------
    _step(5, "REAL-TIME SIMULATION LOOP")
    alert_engine = create_alert_engine(cooldown_seconds=120)

    _info("Running ensemble anomaly predictions...")
    pred_df = detector.predict(df_raw)
    ai_scores      = pred_df["ensemble_score"].values
    anomaly_types  = df_raw["anomaly_type"].values

    _info("Running alert engine on full telemetry batch...")
    all_alerts = alert_engine.process_telemetry_batch(
        df_raw,
        ai_scores=ai_scores,
        anomaly_types=anomaly_types,
    )
    alert_engine.print_summary()
    alert_engine.save_log(ALERT_LOG_PATH)

    # Simulate live printout of critical alerts
    criticals = alert_engine.get_alerts(tier=AlertTier.CRITICAL)
    if criticals:
        print(f"\n  ⚠️  {len(criticals)} CRITICAL ALERTS:")
        for a in criticals[:5]:
            print(f"      [{a.astronaut_id}] {a.message[:90]}")
        if len(criticals) > 5:
            print(f"      ... and {len(criticals)-5} more")
    else:
        print("  ✓  No CRITICAL alerts generated")

    # ------------------------------------------------------------------
    _step(6, "PERFORMANCE EVALUATION")

    # — Anomaly detection
    y_true  = df_raw["is_anomaly"].values
    y_pred  = pred_df["ensemble_label"].values
    y_score = pred_df["ensemble_score"].values

    anom_evaluator = AnomalyEvaluator(
        y_true, y_pred, y_score, metadata=df_raw)
    anom_metrics = anom_evaluator.compute_metrics()

    print(f"\n  Anomaly Detection:")
    print(f"    Accuracy   : {anom_metrics['accuracy']:.4f}")
    print(f"    Precision  : {anom_metrics['precision']:.4f}")
    print(f"    Recall     : {anom_metrics['recall']:.4f}")
    print(f"    F1         : {anom_metrics['f1']:.4f}")
    print(f"    ROC-AUC    : {anom_metrics['roc_auc']:.4f}")
    print(f"    Avg Prec   : {anom_metrics['avg_precision']:.4f}")

    per_ast = anom_evaluator.per_astronaut_metrics()
    if per_ast is not None:
        print(f"\n  Per-Astronaut F1:")
        for ast, row in per_ast.iterrows():
            print(f"    {ast:<22} F1={row['f1']:.3f}  ROC-AUC={row['roc_auc']:.3f}")

    # — Predictive model
    pred_metrics = {}
    if predictor.fitted:
        _info("Evaluating predictive model...")
        pred_metrics = predictor.evaluate(df_raw)
        print(f"\n  Predictive Model (RMSE / MAE / R²):")
        for sig, m in pred_metrics.items():
            print(f"    {sig:<25}  RMSE={m['RMSE']:.3f}  MAE={m['MAE']:.3f}  R²={m['R2']:.3f}")

    # ------------------------------------------------------------------
    _step(7, "VISUALISATION & REPORTS")

    # Anomaly detector plots
    _info("Generating anomaly evaluation plots...")
    plot_paths = anom_evaluator.plot_all(REPORT_DIR)
    for p in plot_paths:
        _ok(f"Saved → {os.path.relpath(p, PROJECT_DIR)}")

    # Predictive metrics plot
    if pred_metrics:
        pred_eval = PredictiveEvaluator(pred_metrics)
        pp = pred_eval.plot_metrics(REPORT_DIR)
        _ok(f"Saved → {os.path.relpath(pp, PROJECT_DIR)}")

    # Biosignal overviews per astronaut
    for ast in list(ASTRONAUT_PROFILES.keys())[:2]:   # first 2 for speed
        _info(f"Generating biosignal overview for {ast}...")
        p = plot_biosignal_overview(df_raw, ast, save_dir=REPORT_DIR)
        if p:
            _ok(f"Saved → {os.path.relpath(p, PROJECT_DIR)}")

    # Final evaluation report
    alert_sum = alert_engine.summary()
    json_p, md_p = generate_report(anom_metrics, pred_metrics, alert_sum, REPORT_DIR)
    _ok(f"Saved → {os.path.relpath(json_p, PROJECT_DIR)}")
    _ok(f"Saved → {os.path.relpath(md_p, PROJECT_DIR)}")

    # ------------------------------------------------------------------
    elapsed = time.time() - t0
    print(f"\n{'='*60}")
    print(f"  ✅  SIMULATION COMPLETE  ({elapsed:.1f} s)")
    print(f"{'='*60}")
    print(f"\n  Results directory : {REPORT_DIR}")
    print(f"  Models directory  : {MODEL_DIR}")
    print(f"  Alert log         : {ALERT_LOG_PATH}")
    print(f"\n  To launch the dashboard, run:")
    print(f"    streamlit run {os.path.join(PROJECT_DIR, 'src', 'dashboard.py')}")
    print()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="AstroHealth AI — Monitoring Simulation",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--hours",        type=int,   default=240,  help="Mission duration (h)")
    p.add_argument("--rate",         type=int,   default=30,   help="Sample rate (s)")
    p.add_argument("--anomaly-prob", type=float, default=0.08, help="Anomaly probability")
    p.add_argument("--epochs",       type=int,   default=25,   help="DL training epochs")
    p.add_argument("--window",       type=int,   default=60,   help="LSTM window size")
    p.add_argument("--horizon",      type=int,   default=10,   help="Forecast horizon")
    p.add_argument("--skip-train",   action="store_true",      help="Skip training, load saved models")
    return p.parse_args()


if __name__ == "__main__":
    run_simulation(_parse_args())
