"""
anomaly_detection.py
====================
AstroHealth AI — Anomaly Detection Module

Implements a three-layer ensemble anomaly detection system:
  Layer 1 — Isolation Forest   (unsupervised, tree-based)
  Layer 2 — One-Class SVM      (unsupervised, kernel-based)
  Layer 3 — LSTM Autoencoder   (deep learning, reconstruction error)

Ensemble vote: anomaly flagged when ≥ 2/3 layers agree.
Provides per-sample anomaly scores, binary labels, and confidence.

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
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.metrics import (classification_report, confusion_matrix,
                             roc_auc_score, average_precision_score)
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

# TensorFlow / Keras (optional — graceful degradation if unavailable)
try:
    import tensorflow as tf
    from tensorflow.keras import layers, Model, callbacks
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False
    print("[WARNING] TensorFlow not found. LSTM Autoencoder disabled.")


# ---------------------------------------------------------------------------
# Feature columns used by anomaly detectors
# ---------------------------------------------------------------------------

ANOMALY_FEATURES: List[str] = [
    "heart_rate", "ecg_qrs_duration", "spo2",
    "systolic_bp", "diastolic_bp", "core_temperature",
    "skin_temperature", "stress_level", "motion_g_force",
    "respiration_rate", "hrv_rmssd", "cortisol_proxy",
    "hydration_index",
]


# ---------------------------------------------------------------------------
# Layer 1 — Isolation Forest
# ---------------------------------------------------------------------------

class IsolationForestDetector:
    """
    Isolation Forest anomaly detector.
    Trained on normal data only; higher anomaly score = more anomalous.
    """

    def __init__(
        self,
        n_estimators: int = 200,
        contamination: float = 0.08,
        random_state: int = 42,
        feature_cols: Optional[List[str]] = None,
    ):
        self.feature_cols = feature_cols or ANOMALY_FEATURES
        self.model = IsolationForest(
            n_estimators=n_estimators,
            contamination=contamination,
            random_state=random_state,
            n_jobs=-1,
        )
        self.scaler = StandardScaler()
        self.fitted = False

    def fit(self, df: pd.DataFrame) -> "IsolationForestDetector":
        X = df[self.feature_cols].fillna(0).values
        X_scaled = self.scaler.fit_transform(X)
        self.model.fit(X_scaled)
        self.fitted = True
        return self

    def predict(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """
        Returns
        -------
        labels : ndarray  — 1 = anomaly, 0 = normal
        scores : ndarray  — higher = more anomalous
        """
        X = df[self.feature_cols].fillna(0).values
        X_scaled = self.scaler.transform(X)
        raw = self.model.predict(X_scaled)           # sklearn: -1 anomaly, +1 normal
        labels = np.where(raw == -1, 1, 0)
        scores = -self.model.score_samples(X_scaled)  # negate → higher = worse
        # Normalize scores to [0, 1]
        scores = (scores - scores.min()) / (scores.max() - scores.min() + 1e-9)
        return labels, scores

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({"model": self.model, "scaler": self.scaler,
                         "feature_cols": self.feature_cols}, f)

    @classmethod
    def load(cls, path: str) -> "IsolationForestDetector":
        with open(path, "rb") as f:
            d = pickle.load(f)
        obj = cls(feature_cols=d["feature_cols"])
        obj.model   = d["model"]
        obj.scaler  = d["scaler"]
        obj.fitted  = True
        return obj


# ---------------------------------------------------------------------------
# Layer 2 — One-Class SVM
# ---------------------------------------------------------------------------

class OneClassSVMDetector:
    """
    One-Class SVM with RBF kernel.
    More sensitive to local density than Isolation Forest.
    Subsample training data for scalability (OC-SVM is O(n²)).
    """

    def __init__(
        self,
        nu: float = 0.08,
        kernel: str = "rbf",
        gamma: str = "scale",
        max_train_samples: int = 5000,
        feature_cols: Optional[List[str]] = None,
    ):
        self.feature_cols      = feature_cols or ANOMALY_FEATURES
        self.max_train_samples = max_train_samples
        self.model = OneClassSVM(nu=nu, kernel=kernel, gamma=gamma)
        self.scaler = StandardScaler()
        self.fitted = False

    def fit(self, df: pd.DataFrame) -> "OneClassSVMDetector":
        X = df[self.feature_cols].fillna(0).values
        if len(X) > self.max_train_samples:
            idx = np.random.choice(len(X), self.max_train_samples, replace=False)
            X = X[idx]
        X_scaled = self.scaler.fit_transform(X)
        self.model.fit(X_scaled)
        self.fitted = True
        return self

    def predict(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        X = df[self.feature_cols].fillna(0).values
        X_scaled = self.scaler.transform(X)
        raw    = self.model.predict(X_scaled)
        labels = np.where(raw == -1, 1, 0)
        scores = -self.model.score_samples(X_scaled)
        scores = (scores - scores.min()) / (scores.max() - scores.min() + 1e-9)
        return labels, scores

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({"model": self.model, "scaler": self.scaler,
                         "feature_cols": self.feature_cols}, f)

    @classmethod
    def load(cls, path: str) -> "OneClassSVMDetector":
        with open(path, "rb") as f:
            d = pickle.load(f)
        obj = cls(feature_cols=d["feature_cols"])
        obj.model   = d["model"]
        obj.scaler  = d["scaler"]
        obj.fitted  = True
        return obj


# ---------------------------------------------------------------------------
# Layer 3 — LSTM Autoencoder
# ---------------------------------------------------------------------------

class LSTMAutoencoderDetector:
    """
    LSTM Autoencoder for sequence-level anomaly detection.
    Anomaly score = mean squared reconstruction error over the window.
    Threshold determined at training time from normal data statistics.
    """

    def __init__(
        self,
        feature_cols:   Optional[List[str]] = None,
        window_size:    int   = 30,
        latent_dim:     int   = 32,
        lstm_units:     int   = 64,
        epochs:         int   = 30,
        batch_size:     int   = 128,
        threshold_pct:  float = 95.0,    # percentile of train errors → threshold
        learning_rate:  float = 1e-3,
    ):
        self.feature_cols  = feature_cols or ANOMALY_FEATURES
        self.window_size   = window_size
        self.latent_dim    = latent_dim
        self.lstm_units    = lstm_units
        self.epochs        = epochs
        self.batch_size    = batch_size
        self.threshold_pct = threshold_pct
        self.learning_rate = learning_rate
        self.scaler        = StandardScaler()
        self.threshold_    : Optional[float] = None
        self.model_        = None
        self.fitted        = False
        self.history_      = None

    # ------------------------------------------------------------------
    def _build_model(self, n_features: int) -> "tf.keras.Model":
        inp = layers.Input(shape=(self.window_size, n_features))

        # Encoder
        enc = layers.LSTM(self.lstm_units, return_sequences=True)(inp)
        enc = layers.Dropout(0.2)(enc)
        enc = layers.LSTM(self.latent_dim, return_sequences=False)(enc)

        # Repeat vector → Decoder
        dec = layers.RepeatVector(self.window_size)(enc)
        dec = layers.LSTM(self.latent_dim, return_sequences=True)(dec)
        dec = layers.Dropout(0.2)(dec)
        dec = layers.LSTM(self.lstm_units, return_sequences=True)(dec)
        out = layers.TimeDistributed(layers.Dense(n_features))(dec)

        model = Model(inputs=inp, outputs=out, name="LSTMAutoencoder")
        model.compile(
            optimizer=tf.keras.optimizers.Adam(self.learning_rate),
            loss="mse",
        )
        return model

    # ------------------------------------------------------------------
    def _build_sequences(self, X: np.ndarray) -> np.ndarray:
        seqs = []
        for i in range(len(X) - self.window_size + 1):
            seqs.append(X[i: i + self.window_size])
        return np.array(seqs, dtype=np.float32)

    # ------------------------------------------------------------------
    def fit(self, df: pd.DataFrame, verbose: int = 0) -> "LSTMAutoencoderDetector":
        if not TF_AVAILABLE:
            print("[WARN] TensorFlow unavailable — LSTM Autoencoder skipped.")
            return self

        X = df[self.feature_cols].fillna(0).values
        X_scaled = self.scaler.fit_transform(X)
        seqs = self._build_sequences(X_scaled)

        n_features = len(self.feature_cols)
        self.model_ = self._build_model(n_features)

        cb = [
            callbacks.EarlyStopping(monitor="val_loss", patience=5,
                                    restore_best_weights=True),
            callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                        patience=3, min_lr=1e-5),
        ]

        self.history_ = self.model_.fit(
            seqs, seqs,
            epochs=self.epochs,
            batch_size=self.batch_size,
            validation_split=0.15,
            callbacks=cb,
            verbose=verbose,
            shuffle=True,
        )

        # Compute reconstruction errors on training data → set threshold
        reconstructed = self.model_.predict(seqs, verbose=0)
        errors = np.mean(np.square(seqs - reconstructed), axis=(1, 2))
        self.threshold_ = float(np.percentile(errors, self.threshold_pct))
        self.fitted = True
        return self

    # ------------------------------------------------------------------
    def predict(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """
        Returns per-sample labels and scores.
        Samples within the first (window_size-1) rows cannot form a full
        window; they inherit the score of the first complete window.
        """
        n = len(df)
        if not TF_AVAILABLE or not self.fitted or self.model_ is None:
            # Fallback: return all zeros
            return np.zeros(n, dtype=int), np.zeros(n, dtype=float)

        X = df[self.feature_cols].fillna(0).values
        X_scaled = self.scaler.transform(X)
        seqs = self._build_sequences(X_scaled)

        reconstructed = self.model_.predict(seqs, verbose=0)
        win_errors = np.mean(np.square(seqs - reconstructed), axis=(1, 2))

        # Map window errors back to sample indices (last sample of window)
        sample_errors = np.full(n, win_errors[0])
        for i, err in enumerate(win_errors):
            sample_errors[i + self.window_size - 1] = err

        # Normalize scores
        scores = (sample_errors - sample_errors.min()) / \
                 (sample_errors.max() - sample_errors.min() + 1e-9)
        labels = (sample_errors > self.threshold_).astype(int)
        return labels, scores

    def save(self, model_dir: str) -> None:
        os.makedirs(model_dir, exist_ok=True)
        if self.model_:
            self.model_.save(os.path.join(model_dir, "lstm_ae_model.keras"))
        meta = {
            "scaler": self.scaler,
            "threshold_": self.threshold_,
            "feature_cols": self.feature_cols,
            "window_size": self.window_size,
        }
        with open(os.path.join(model_dir, "lstm_ae_meta.pkl"), "wb") as f:
            pickle.dump(meta, f)

    @classmethod
    def load(cls, model_dir: str) -> "LSTMAutoencoderDetector":
        with open(os.path.join(model_dir, "lstm_ae_meta.pkl"), "rb") as f:
            meta = pickle.load(f)
        obj = cls(feature_cols=meta["feature_cols"],
                  window_size=meta["window_size"])
        obj.scaler     = meta["scaler"]
        obj.threshold_ = meta["threshold_"]
        if TF_AVAILABLE:
            obj.model_ = tf.keras.models.load_model(
                os.path.join(model_dir, "lstm_ae_model.keras"))
        obj.fitted = True
        return obj


# ---------------------------------------------------------------------------
# Ensemble Anomaly Detector
# ---------------------------------------------------------------------------

class EnsembleAnomalyDetector:
    """
    Three-layer ensemble combining Isolation Forest, One-Class SVM,
    and LSTM Autoencoder via majority vote.

    Confidence = fraction of detectors that agree × mean anomaly score.
    """

    def __init__(
        self,
        if_contamination:  float = 0.08,
        svm_nu:            float = 0.08,
        lstm_window:       int   = 30,
        lstm_epochs:       int   = 30,
        vote_threshold:    int   = 2,     # out of 3 detectors
        feature_cols:      Optional[List[str]] = None,
    ):
        self.vote_threshold = vote_threshold
        self.feature_cols   = feature_cols or ANOMALY_FEATURES

        self.if_detector   = IsolationForestDetector(
            contamination=if_contamination, feature_cols=self.feature_cols)
        self.svm_detector  = OneClassSVMDetector(
            nu=svm_nu, feature_cols=self.feature_cols)
        self.lstm_detector = LSTMAutoencoderDetector(
            window_size=lstm_window, epochs=lstm_epochs,
            feature_cols=self.feature_cols)

        self.fitted = False

    # ------------------------------------------------------------------
    def fit(self, df: pd.DataFrame, verbose: int = 0) -> "EnsembleAnomalyDetector":
        # Train on normal data only (is_anomaly == 0)
        if "is_anomaly" in df.columns:
            train_df = df[df["is_anomaly"] == 0].copy()
        else:
            train_df = df.copy()

        print("  [Ensemble] Fitting Isolation Forest...")
        self.if_detector.fit(train_df)

        print("  [Ensemble] Fitting One-Class SVM...")
        self.svm_detector.fit(train_df)

        if TF_AVAILABLE:
            print("  [Ensemble] Fitting LSTM Autoencoder...")
            self.lstm_detector.fit(train_df, verbose=verbose)

        self.fitted = True
        return self

    # ------------------------------------------------------------------
    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Run ensemble prediction.

        Returns
        -------
        pd.DataFrame with columns:
            if_label, if_score,
            svm_label, svm_score,
            lstm_label, lstm_score,
            ensemble_votes, ensemble_label, ensemble_score, confidence
        """
        if_labels,   if_scores   = self.if_detector.predict(df)
        svm_labels,  svm_scores  = self.svm_detector.predict(df)
        lstm_labels, lstm_scores = self.lstm_detector.predict(df)

        votes          = if_labels + svm_labels + lstm_labels
        ensemble_label = (votes >= self.vote_threshold).astype(int)
        ensemble_score = (if_scores + svm_scores + lstm_scores) / 3.0
        confidence     = (votes / 3.0) * ensemble_score

        result = df.copy()
        result["if_label"]       = if_labels
        result["if_score"]       = np.round(if_scores,   4)
        result["svm_label"]      = svm_labels
        result["svm_score"]      = np.round(svm_scores,  4)
        result["lstm_label"]     = lstm_labels
        result["lstm_score"]     = np.round(lstm_scores, 4)
        result["ensemble_votes"] = votes
        result["ensemble_label"] = ensemble_label
        result["ensemble_score"] = np.round(ensemble_score, 4)
        result["confidence"]     = np.round(confidence, 4)
        return result

    # ------------------------------------------------------------------
    def evaluate(self, df: pd.DataFrame) -> Dict:
        """
        Evaluate ensemble against ground-truth labels.
        Requires 'is_anomaly' column in df.
        """
        result = self.predict(df)
        y_true = df["is_anomaly"].values
        y_pred = result["ensemble_label"].values
        y_score = result["ensemble_score"].values

        report = classification_report(
            y_true, y_pred,
            target_names=["Normal", "Anomaly"],
            output_dict=True,
            zero_division=0,
        )
        metrics = {
            "classification_report": report,
            "confusion_matrix":      confusion_matrix(y_true, y_pred).tolist(),
            "roc_auc":               float(roc_auc_score(y_true, y_score)),
            "avg_precision":         float(average_precision_score(y_true, y_score)),
            "accuracy":              float(report["accuracy"]),
            "precision_anomaly":     float(report["Anomaly"]["precision"]),
            "recall_anomaly":        float(report["Anomaly"]["recall"]),
            "f1_anomaly":            float(report["Anomaly"]["f1-score"]),
        }
        return metrics

    # ------------------------------------------------------------------
    def save(self, save_dir: str) -> None:
        os.makedirs(save_dir, exist_ok=True)
        self.if_detector.save(os.path.join(save_dir, "isolation_forest.pkl"))
        self.svm_detector.save(os.path.join(save_dir, "one_class_svm.pkl"))
        self.lstm_detector.save(os.path.join(save_dir, "lstm_autoencoder"))

    @classmethod
    def load(cls, save_dir: str) -> "EnsembleAnomalyDetector":
        obj = cls()
        obj.if_detector   = IsolationForestDetector.load(
            os.path.join(save_dir, "isolation_forest.pkl"))
        obj.svm_detector  = OneClassSVMDetector.load(
            os.path.join(save_dir, "one_class_svm.pkl"))
        obj.lstm_detector = LSTMAutoencoderDetector.load(
            os.path.join(save_dir, "lstm_autoencoder"))
        obj.fitted = True
        return obj


# ---------------------------------------------------------------------------
# Quick self-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.dirname(__file__))
    from sensors import generate_full_dataset

    print("Generating test data (48 h)...")
    df = generate_full_dataset(mission_duration_hours=48, verbose=False)
    print(f"  Dataset: {df.shape}, anomalies: {df['is_anomaly'].sum()}")

    detector = EnsembleAnomalyDetector(lstm_epochs=5)
    detector.fit(df)

    result = detector.predict(df)
    metrics = detector.evaluate(df)
    print(f"\n  ROC-AUC       : {metrics['roc_auc']:.4f}")
    print(f"  Avg Precision : {metrics['avg_precision']:.4f}")
    print(f"  F1 (Anomaly)  : {metrics['f1_anomaly']:.4f}")
    print("✓ Anomaly Detection module OK")
