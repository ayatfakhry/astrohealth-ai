"""
biosignal_preprocessing.py
===========================
AstroHealth AI — Biosignal Preprocessing Pipeline

Provides a modular, sklearn-compatible pipeline for cleaning,
normalizing, feature-engineering, and windowing astronaut telemetry:

  Stage 1  — Missing value imputation (forward-fill + median fallback)
  Stage 2  — Outlier clipping (IQR-based per signal)
  Stage 3  — Butterworth low-pass filtering (configurable cutoff)
  Stage 4  — Statistical feature extraction over rolling windows
  Stage 5  — Normalization (StandardScaler / MinMaxScaler)
  Stage 6  — Sliding-window sequence builder for LSTM input

Author  : AstroHealth AI Research Team
License : MIT
"""

from __future__ import annotations

import warnings
from typing import List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler

warnings.filterwarnings("ignore")


# ---------------------------------------------------------------------------
# Signal column registry
# ---------------------------------------------------------------------------

BIOSIGNAL_COLS: List[str] = [
    "heart_rate",
    "ecg_qrs_duration",
    "spo2",
    "systolic_bp",
    "diastolic_bp",
    "core_temperature",
    "skin_temperature",
    "stress_level",
    "motion_g_force",
    "respiration_rate",
    "sleep_quality",
    "hrv_rmssd",
    "cortisol_proxy",
    "hydration_index",
    "radiation_dose",
]

META_COLS: List[str] = [
    "timestamp",
    "astronaut_id",
    "mission_phase",
    "anomaly_type",
    "anomaly_severity",
    "is_anomaly",
]


# ---------------------------------------------------------------------------
# Stage 1 — Missing Value Imputer
# ---------------------------------------------------------------------------

class BiosignalImputer(BaseEstimator, TransformerMixin):
    """
    Forward-fill then median-fill per astronaut per signal.
    Robust against sensor dropouts common in telemetry streams.
    """

    def __init__(self, cols: Optional[List[str]] = None):
        self.cols = cols or BIOSIGNAL_COLS

    def fit(self, X: pd.DataFrame, y=None):
        self.medians_ = X[self.cols].median()
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        for col in self.cols:
            if col in df.columns:
                # Forward-fill within each astronaut's time series
                if "astronaut_id" in df.columns:
                    df[col] = df.groupby("astronaut_id")[col].transform(
                        lambda s: s.ffill().bfill()
                    )
                else:
                    df[col] = df[col].ffill().bfill()
                # Global median fallback for any remaining NaN
                df[col] = df[col].fillna(self.medians_[col])
        return df


# ---------------------------------------------------------------------------
# Stage 2 — IQR-Based Outlier Clipper
# ---------------------------------------------------------------------------

class IQRClipper(BaseEstimator, TransformerMixin):
    """
    Clips extreme outliers to [Q1 - k*IQR, Q3 + k*IQR].
    Preserves injected anomalies that fall within the physiological
    plausibility window (handled by domain-aware k).
    """

    def __init__(self, cols: Optional[List[str]] = None, k: float = 4.0):
        self.cols = cols or BIOSIGNAL_COLS
        self.k = k

    def fit(self, X: pd.DataFrame, y=None):
        self.bounds_: dict = {}
        for col in self.cols:
            if col in X.columns:
                q1, q3 = X[col].quantile([0.01, 0.99])
                iqr = q3 - q1
                self.bounds_[col] = (q1 - self.k * iqr, q3 + self.k * iqr)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        for col, (lo, hi) in self.bounds_.items():
            if col in df.columns:
                df[col] = df[col].clip(lower=lo, upper=hi)
        return df


# ---------------------------------------------------------------------------
# Stage 3 — Low-Pass Butterworth Filter
# ---------------------------------------------------------------------------

class ButterworthFilter(BaseEstimator, TransformerMixin):
    """
    Zero-phase Butterworth low-pass filter per signal column.
    Removes high-frequency noise while preserving trend information.
    Applies per-astronaut to avoid boundary artifacts.
    """

    def __init__(
        self,
        cols: Optional[List[str]] = None,
        cutoff_hz: float = 0.05,
        sample_rate_hz: float = 1 / 30,
        order: int = 4,
    ):
        self.cols = cols or BIOSIGNAL_COLS
        self.cutoff_hz = cutoff_hz
        self.sample_rate_hz = sample_rate_hz
        self.order = order

    def fit(self, X: pd.DataFrame, y=None):
        nyq = 0.5 * self.sample_rate_hz
        normal_cutoff = min(self.cutoff_hz / nyq, 0.99)
        self.b_, self.a_ = butter(self.order, normal_cutoff, btype="low", analog=False)
        return self

    def _apply_filter(self, series: pd.Series) -> pd.Series:
        if len(series) < 3 * max(len(self.b_), len(self.a_)):
            return series  # too short to filter
        try:
            filtered = filtfilt(self.b_, self.a_, series.values)
            return pd.Series(filtered, index=series.index)
        except Exception:
            return series

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        for col in self.cols:
            if col not in df.columns:
                continue
            if "astronaut_id" in df.columns:
                df[col] = df.groupby("astronaut_id")[col].transform(self._apply_filter)
            else:
                df[col] = self._apply_filter(df[col])
        return df


# ---------------------------------------------------------------------------
# Stage 4 — Rolling Statistical Feature Extractor
# ---------------------------------------------------------------------------

class RollingFeatureExtractor(BaseEstimator, TransformerMixin):
    """
    Computes rolling window statistics for each biosignal.
    Generates mean, std, min, max, range, and rate-of-change features.
    These serve as inputs to the anomaly detection and predictive models.
    """

    def __init__(
        self,
        cols: Optional[List[str]] = None,
        window_sizes: Optional[List[int]] = None,
        compute_roc: bool = True,
    ):
        self.cols = cols or BIOSIGNAL_COLS
        self.window_sizes = window_sizes or [5, 20]   # samples (≈2.5 min, 10 min)
        self.compute_roc = compute_roc

    def fit(self, X: pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()

        def _rolling_features(group: pd.DataFrame) -> pd.DataFrame:
            g = group.copy()
            for col in self.cols:
                if col not in g.columns:
                    continue
                s = g[col]
                for w in self.window_sizes:
                    r = s.rolling(w, min_periods=1)
                    tag = f"w{w}"
                    g[f"{col}_{tag}_mean"] = r.mean()
                    g[f"{col}_{tag}_std"]  = r.std().fillna(0)
                    g[f"{col}_{tag}_min"]  = r.min()
                    g[f"{col}_{tag}_max"]  = r.max()
                    g[f"{col}_{tag}_range"] = g[f"{col}_{tag}_max"] - g[f"{col}_{tag}_min"]
                if self.compute_roc:
                    g[f"{col}_roc"] = s.diff().fillna(0)
            return g

        if "astronaut_id" in df.columns:
            df = df.groupby("astronaut_id", group_keys=False).apply(_rolling_features)
        else:
            df = _rolling_features(df)

        return df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Stage 5 — Scaler Wrapper
# ---------------------------------------------------------------------------

class BiosignalScaler(BaseEstimator, TransformerMixin):
    """
    Wraps sklearn StandardScaler or MinMaxScaler for biosignal columns only.
    Meta-columns (timestamps, labels) are preserved unchanged.
    """

    def __init__(
        self,
        method: str = "standard",      # "standard" | "minmax"
        feature_cols: Optional[List[str]] = None,
    ):
        self.method = method
        self.feature_cols = feature_cols  # determined at fit time if None

    def fit(self, X: pd.DataFrame, y=None):
        numeric = X.select_dtypes(include=[np.number]).columns.tolist()
        label_cols = ["is_anomaly", "anomaly_severity"]
        self.feature_cols_ = self.feature_cols or [
            c for c in numeric if c not in label_cols
        ]
        self.scaler_ = (
            StandardScaler() if self.method == "standard" else MinMaxScaler()
        )
        self.scaler_.fit(X[self.feature_cols_].fillna(0))
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        scaled = self.scaler_.transform(df[self.feature_cols_].fillna(0))
        df[self.feature_cols_] = scaled
        return df

    def inverse_transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        original = self.scaler_.inverse_transform(df[self.feature_cols_].fillna(0))
        df[self.feature_cols_] = original
        return df


# ---------------------------------------------------------------------------
# Stage 6 — Sliding Window Sequence Builder (for LSTM)
# ---------------------------------------------------------------------------

def build_sequences(
    df: pd.DataFrame,
    feature_cols: List[str],
    target_col: str,
    window_size: int = 60,
    horizon: int = 1,
    step: int = 1,
    per_astronaut: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build (X_seq, y_seq) for LSTM training.

    Parameters
    ----------
    df : pd.DataFrame
        Preprocessed, scaled DataFrame (single or multi-astronaut).
    feature_cols : List[str]
        Input feature columns for each timestep.
    target_col : str
        Target column to predict.
    window_size : int
        Number of past timesteps in each input sequence.
    horizon : int
        Number of future steps to predict (1 = next step).
    step : int
        Stride between windows.
    per_astronaut : bool
        If True, builds sequences within each astronaut's contiguous data
        to prevent cross-astronaut contamination.

    Returns
    -------
    X : ndarray of shape (n_windows, window_size, n_features)
    y : ndarray of shape (n_windows,)
    """
    X_list, y_list = [], []

    def _extract(sub: pd.DataFrame):
        data   = sub[feature_cols].values.astype(np.float32)
        target = sub[target_col].values.astype(np.float32)
        for start in range(0, len(data) - window_size - horizon + 1, step):
            end = start + window_size
            X_list.append(data[start:end])
            y_list.append(target[end + horizon - 1])

    if per_astronaut and "astronaut_id" in df.columns:
        for _, grp in df.groupby("astronaut_id"):
            _extract(grp.reset_index(drop=True))
    else:
        _extract(df.reset_index(drop=True))

    if not X_list:
        return np.empty((0, window_size, len(feature_cols))), np.empty((0,))

    return np.array(X_list, dtype=np.float32), np.array(y_list, dtype=np.float32)


# ---------------------------------------------------------------------------
# Public pipeline builder
# ---------------------------------------------------------------------------

def build_preprocessing_pipeline(
    filter_signals: bool = True,
    extract_features: bool = True,
    scale: bool = True,
    scaler_method: str = "standard",
    clip_k: float = 4.0,
) -> Pipeline:
    """
    Construct the end-to-end preprocessing pipeline.

    Parameters
    ----------
    filter_signals : bool
        Include Butterworth low-pass filter stage.
    extract_features : bool
        Include rolling feature extraction stage.
    scale : bool
        Include signal scaling stage.
    scaler_method : str
        "standard" (zero-mean, unit-variance) or "minmax" ([0,1]).
    clip_k : float
        IQR multiplier for outlier clipping.

    Returns
    -------
    sklearn.pipeline.Pipeline
    """
    steps = [
        ("imputer", BiosignalImputer()),
        ("clipper", IQRClipper(k=clip_k)),
    ]
    if filter_signals:
        steps.append(("filter", ButterworthFilter()))
    if extract_features:
        steps.append(("features", RollingFeatureExtractor()))
    if scale:
        steps.append(("scaler", BiosignalScaler(method=scaler_method)))

    return Pipeline(steps)


# ---------------------------------------------------------------------------
# Convenience: fit-transform on a full DataFrame
# ---------------------------------------------------------------------------

def preprocess_dataframe(
    df: pd.DataFrame,
    pipeline: Optional[Pipeline] = None,
    **pipeline_kwargs,
) -> Tuple[pd.DataFrame, Pipeline]:
    """
    Preprocess a raw telemetry DataFrame.

    Returns
    -------
    df_processed : pd.DataFrame
    fitted_pipeline : Pipeline
    """
    if pipeline is None:
        pipeline = build_preprocessing_pipeline(**pipeline_kwargs)

    # Preserve meta columns
    meta = df[[c for c in META_COLS if c in df.columns]].copy()

    df_processed = pipeline.fit_transform(df)

    # Re-attach meta columns in case they were dropped
    for col in meta.columns:
        if col not in df_processed.columns:
            df_processed[col] = meta[col].values

    return df_processed, pipeline


# ---------------------------------------------------------------------------
# Quick self-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    from sensors import generate_full_dataset
    print("Generating small test dataset...")
    raw = generate_full_dataset(mission_duration_hours=24, verbose=False)
    print(f"  Raw shape: {raw.shape}")

    processed, pipe = preprocess_dataframe(raw)
    print(f"  Processed shape: {processed.shape}")
    print(f"  Pipeline steps: {[s[0] for s in pipe.steps]}")

    feat_cols = [c for c in processed.columns
                 if c not in META_COLS and processed[c].dtype != object]
    X, y = build_sequences(processed, feat_cols, "is_anomaly", window_size=30)
    print(f"  LSTM sequences X: {X.shape}, y: {y.shape}")
    print("✓ Preprocessing pipeline OK")
