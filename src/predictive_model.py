"""
predictive_model.py
===================
AstroHealth AI — Predictive Health Event Model

LSTM / Bidirectional-LSTM model for multi-step-ahead biosignal forecasting.
Predicts next N timesteps of key biosignals so mission controllers can
anticipate critical health events 5–15 minutes before they occur.

Architecture:
  Input  → BiLSTM(128) → Dropout → LSTM(64) → Dropout
         → Dense(32, relu) → Dense(n_outputs)

Multi-output: simultaneously forecasts heart_rate, spo2, systolic_bp,
core_temperature, stress_level, hrv_rmssd (the 6 highest-risk signals).

Author  : AstroHealth AI Research Team
License : MIT
"""

from __future__ import annotations

import os
import pickle
import warnings
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

try:
    import tensorflow as tf
    from tensorflow.keras import layers, Model, callbacks, regularizers
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False
    print("[WARNING] TensorFlow not found. Predictive model disabled.")


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

FORECAST_TARGETS: List[str] = [
    "heart_rate",
    "spo2",
    "systolic_bp",
    "core_temperature",
    "stress_level",
    "hrv_rmssd",
]

DEFAULT_INPUT_FEATURES: List[str] = [
    "heart_rate", "ecg_qrs_duration", "spo2",
    "systolic_bp", "diastolic_bp", "core_temperature",
    "skin_temperature", "stress_level", "motion_g_force",
    "respiration_rate", "hrv_rmssd", "cortisol_proxy",
    "hydration_index",
]


# ---------------------------------------------------------------------------
# Sequence builder (multi-output variant)
# ---------------------------------------------------------------------------

def build_forecast_sequences(
    df: pd.DataFrame,
    input_cols: List[str],
    target_cols: List[str],
    window_size: int = 60,
    horizon: int = 10,
    step: int = 1,
    per_astronaut: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build (X, Y) for multi-step multi-output forecasting.

    X shape : (n_samples, window_size, n_input_features)
    Y shape : (n_samples, horizon, n_target_features)
    """
    X_list, Y_list = [], []

    def _extract(sub: pd.DataFrame):
        inp = sub[input_cols].values.astype(np.float32)
        tgt = sub[target_cols].values.astype(np.float32)
        max_start = len(inp) - window_size - horizon + 1
        for s in range(0, max_start, step):
            X_list.append(inp[s: s + window_size])
            Y_list.append(tgt[s + window_size: s + window_size + horizon])

    if per_astronaut and "astronaut_id" in df.columns:
        for _, grp in df.groupby("astronaut_id"):
            _extract(grp.reset_index(drop=True))
    else:
        _extract(df.reset_index(drop=True))

    if not X_list:
        return (np.empty((0, window_size, len(input_cols))),
                np.empty((0, horizon, len(target_cols))))

    return (np.array(X_list, dtype=np.float32),
            np.array(Y_list, dtype=np.float32))


# ---------------------------------------------------------------------------
# Bidirectional LSTM Predictor
# ---------------------------------------------------------------------------

class AstroHealthPredictor:
    """
    Bidirectional LSTM model for multi-step-ahead biosignal forecasting.

    Trains on (window → horizon) pairs, predicts future signal trajectory.
    Critical event prediction: if any predicted value crosses a clinical
    threshold, an early-warning flag is raised.
    """

    # Clinical thresholds for early-warning flags
    CRITICAL_THRESHOLDS: Dict[str, Dict] = {
        "heart_rate":      {"high": 130, "low": 45},
        "spo2":            {"high": 101, "low": 90},
        "systolic_bp":     {"high": 170, "low": 80},
        "core_temperature":{"high": 38.5,"low": 35.5},
        "stress_level":    {"high": 8,   "low": 0},
        "hrv_rmssd":       {"high": 200, "low": 10},
    }

    def __init__(
        self,
        input_cols:    Optional[List[str]] = None,
        target_cols:   Optional[List[str]] = None,
        window_size:   int   = 60,
        horizon:       int   = 10,
        lstm_units_1:  int   = 128,
        lstm_units_2:  int   = 64,
        dense_units:   int   = 32,
        dropout_rate:  float = 0.25,
        l2_reg:        float = 1e-4,
        epochs:        int   = 50,
        batch_size:    int   = 128,
        learning_rate: float = 1e-3,
        step:          int   = 2,
    ):
        self.input_cols    = input_cols  or DEFAULT_INPUT_FEATURES
        self.target_cols   = target_cols or FORECAST_TARGETS
        self.window_size   = window_size
        self.horizon       = horizon
        self.lstm_units_1  = lstm_units_1
        self.lstm_units_2  = lstm_units_2
        self.dense_units   = dense_units
        self.dropout_rate  = dropout_rate
        self.l2_reg        = l2_reg
        self.epochs        = epochs
        self.batch_size    = batch_size
        self.learning_rate = learning_rate
        self.step          = step

        self.input_scaler  = StandardScaler()
        self.target_scaler = StandardScaler()
        self.model_        = None
        self.history_      = None
        self.fitted        = False

    # ------------------------------------------------------------------
    def _build_model(self) -> "tf.keras.Model":
        n_in  = len(self.input_cols)
        n_out = len(self.target_cols)
        reg   = regularizers.l2(self.l2_reg)

        inp = layers.Input(shape=(self.window_size, n_in), name="biosignal_input")

        # Bidirectional LSTM encoder
        x = layers.Bidirectional(
            layers.LSTM(self.lstm_units_1, return_sequences=True,
                        kernel_regularizer=reg),
            name="bi_lstm_1"
        )(inp)
        x = layers.Dropout(self.dropout_rate)(x)
        x = layers.LSTM(self.lstm_units_2, return_sequences=False,
                        kernel_regularizer=reg, name="lstm_2")(x)
        x = layers.Dropout(self.dropout_rate)(x)
        x = layers.Dense(self.dense_units, activation="relu",
                         kernel_regularizer=reg)(x)

        # Decoder: repeat → LSTM → output per horizon step
        x = layers.RepeatVector(self.horizon)(x)
        x = layers.LSTM(self.dense_units, return_sequences=True)(x)
        out = layers.TimeDistributed(
            layers.Dense(n_out), name="forecast_output"
        )(x)

        model = Model(inputs=inp, outputs=out, name="AstroHealthPredictor")
        model.compile(
            optimizer=tf.keras.optimizers.Adam(
                learning_rate=self.learning_rate,
                clipnorm=1.0,
            ),
            loss="huber",    # robust to occasional spike anomalies
            metrics=["mae"],
        )
        return model

    # ------------------------------------------------------------------
    def fit(
        self,
        df: pd.DataFrame,
        validation_split: float = 0.15,
        verbose: int = 0,
        results_dir: Optional[str] = None,
    ) -> "AstroHealthPredictor":
        if not TF_AVAILABLE:
            print("[WARN] TensorFlow unavailable — Predictive model skipped.")
            return self

        print("  [Predictor] Building sequences...")
        # Scale inputs and targets separately
        in_data  = df[self.input_cols].fillna(0).values
        tgt_data = df[self.target_cols].fillna(0).values
        df_scaled = df.copy()
        df_scaled[self.input_cols]  = self.input_scaler.fit_transform(in_data)
        df_scaled[self.target_cols] = self.target_scaler.fit_transform(tgt_data)

        X, Y = build_forecast_sequences(
            df_scaled, self.input_cols, self.target_cols,
            window_size=self.window_size, horizon=self.horizon,
            step=self.step,
        )
        if len(X) == 0:
            print("[WARN] Not enough data for sequences.")
            return self

        print(f"  [Predictor] X={X.shape}, Y={Y.shape}")
        self.model_ = self._build_model()

        cb = [
            callbacks.EarlyStopping(monitor="val_loss", patience=8,
                                    restore_best_weights=True, verbose=0),
            callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                        patience=4, min_lr=1e-6, verbose=0),
        ]

        self.history_ = self.model_.fit(
            X, Y,
            epochs=self.epochs,
            batch_size=self.batch_size,
            validation_split=validation_split,
            callbacks=cb,
            verbose=verbose,
            shuffle=True,
        )
        self.fitted = True

        if results_dir:
            self._save_training_plot(results_dir)

        return self

    # ------------------------------------------------------------------
    def predict(
        self,
        df: pd.DataFrame,
        return_df: bool = True,
    ) -> Tuple[np.ndarray, Optional[pd.DataFrame]]:
        """
        Predict future biosignal trajectories.

        Returns
        -------
        predictions : ndarray (n_samples, horizon, n_targets) — original scale
        summary_df  : DataFrame with predicted stats per sample (if return_df)
        """
        if not TF_AVAILABLE or not self.fitted:
            dummy = np.zeros((1, self.horizon, len(self.target_cols)))
            return dummy, None

        df_scaled = df.copy()
        df_scaled[self.input_cols] = self.input_scaler.transform(
            df[self.input_cols].fillna(0).values)
        if "astronaut_id" in df.columns:
            df_scaled[self.target_cols] = self.target_scaler.transform(
                df[self.target_cols].fillna(0).values)

        X, _ = build_forecast_sequences(
            df_scaled, self.input_cols, self.target_cols,
            window_size=self.window_size, horizon=self.horizon,
            step=self.window_size,   # non-overlapping for summary
        )
        if len(X) == 0:
            return np.zeros((1, self.horizon, len(self.target_cols))), None

        y_scaled = self.model_.predict(X, verbose=0)
        # Inverse transform: reshape for scaler
        n, h, f = y_scaled.shape
        y_orig = self.target_scaler.inverse_transform(
            y_scaled.reshape(-1, f)).reshape(n, h, f)

        if not return_df:
            return y_orig, None

        # Build summary DataFrame: mean forecast per window
        rows = []
        for i, window_pred in enumerate(y_orig):
            row = {"window_idx": i}
            for j, col in enumerate(self.target_cols):
                row[f"{col}_pred_mean"]  = float(window_pred[:, j].mean())
                row[f"{col}_pred_min"]   = float(window_pred[:, j].min())
                row[f"{col}_pred_max"]   = float(window_pred[:, j].max())
                # Early-warning flag
                thresh = self.CRITICAL_THRESHOLDS.get(col, {})
                over  = thresh.get("high", np.inf)
                under = thresh.get("low",  -np.inf)
                row[f"{col}_critical_flag"] = int(
                    window_pred[:, j].max() >= over or
                    window_pred[:, j].min() <= under
                )
            rows.append(row)

        return y_orig, pd.DataFrame(rows)

    # ------------------------------------------------------------------
    def evaluate(self, df: pd.DataFrame) -> Dict[str, Dict]:
        """Compute RMSE, MAE, R² per target signal."""
        if not self.fitted:
            return {}

        df_scaled = df.copy()
        df_scaled[self.input_cols] = self.input_scaler.transform(
            df[self.input_cols].fillna(0).values)
        df_scaled[self.target_cols] = self.target_scaler.transform(
            df[self.target_cols].fillna(0).values)

        X, Y = build_forecast_sequences(
            df_scaled, self.input_cols, self.target_cols,
            window_size=self.window_size, horizon=self.horizon,
            step=self.step,
        )
        if len(X) == 0:
            return {}

        y_pred_scaled = self.model_.predict(X, verbose=0)
        n, h, f = y_pred_scaled.shape
        y_pred = self.target_scaler.inverse_transform(
            y_pred_scaled.reshape(-1, f)).reshape(n, h, f)
        y_true = self.target_scaler.inverse_transform(
            Y.reshape(-1, f)).reshape(n, h, f)

        metrics = {}
        for j, col in enumerate(self.target_cols):
            true_flat = y_true[:, :, j].ravel()
            pred_flat = y_pred[:, :, j].ravel()
            metrics[col] = {
                "RMSE": float(np.sqrt(mean_squared_error(true_flat, pred_flat))),
                "MAE":  float(mean_absolute_error(true_flat, pred_flat)),
                "R2":   float(r2_score(true_flat, pred_flat)),
            }
        return metrics

    # ------------------------------------------------------------------
    def _save_training_plot(self, results_dir: str) -> None:
        if self.history_ is None:
            return
        os.makedirs(os.path.join(results_dir, "reports"), exist_ok=True)
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        h = self.history_.history

        axes[0].plot(h["loss"],     label="Train Loss", color="#0096FF")
        axes[0].plot(h["val_loss"], label="Val Loss",   color="#FF6B35")
        axes[0].set_title("Training & Validation Loss (Huber)")
        axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Loss")
        axes[0].legend(); axes[0].grid(alpha=0.3)

        axes[1].plot(h["mae"],     label="Train MAE", color="#0096FF")
        axes[1].plot(h["val_mae"], label="Val MAE",   color="#FF6B35")
        axes[1].set_title("Training & Validation MAE")
        axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("MAE")
        axes[1].legend(); axes[1].grid(alpha=0.3)

        plt.suptitle("AstroHealth AI — Predictive Model Training", fontsize=13, y=1.02)
        plt.tight_layout()
        path = os.path.join(results_dir, "reports", "predictor_training_curves.png")
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"  [Predictor] Training plot saved → {path}")

    # ------------------------------------------------------------------
    def save(self, model_dir: str) -> None:
        os.makedirs(model_dir, exist_ok=True)
        if self.model_:
            self.model_.save(os.path.join(model_dir, "predictor_model.keras"))
        meta = {
            "input_scaler":  self.input_scaler,
            "target_scaler": self.target_scaler,
            "input_cols":    self.input_cols,
            "target_cols":   self.target_cols,
            "window_size":   self.window_size,
            "horizon":       self.horizon,
        }
        with open(os.path.join(model_dir, "predictor_meta.pkl"), "wb") as f:
            pickle.dump(meta, f)
        print(f"  [Predictor] Model saved → {model_dir}")

    @classmethod
    def load(cls, model_dir: str) -> "AstroHealthPredictor":
        with open(os.path.join(model_dir, "predictor_meta.pkl"), "rb") as f:
            meta = pickle.load(f)
        obj = cls(input_cols=meta["input_cols"], target_cols=meta["target_cols"],
                  window_size=meta["window_size"], horizon=meta["horizon"])
        obj.input_scaler  = meta["input_scaler"]
        obj.target_scaler = meta["target_scaler"]
        if TF_AVAILABLE:
            obj.model_ = tf.keras.models.load_model(
                os.path.join(model_dir, "predictor_model.keras"))
        obj.fitted = True
        return obj


# ---------------------------------------------------------------------------
# Quick self-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.dirname(__file__))
    from sensors import generate_full_dataset

    print("Generating test data (72 h)...")
    df = generate_full_dataset(mission_duration_hours=72, verbose=False)

    predictor = AstroHealthPredictor(epochs=3, window_size=30, horizon=5, step=5)
    predictor.fit(df, verbose=0)

    preds, summary = predictor.predict(df)
    print(f"  Predictions shape: {preds.shape}")
    print(f"  Summary rows: {len(summary)}")

    metrics = predictor.evaluate(df)
    for sig, m in metrics.items():
        print(f"  {sig:25s}  RMSE={m['RMSE']:.3f}  MAE={m['MAE']:.3f}  R²={m['R2']:.3f}")

    print("✓ Predictive model OK")
