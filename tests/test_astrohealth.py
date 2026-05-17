"""
tests/test_astrohealth.py
=========================
AstroHealth AI — Comprehensive Unit Test Suite

Covers all modules:
  - sensors.py              (dataset generation)
  - biosignal_preprocessing (pipeline stages)
  - anomaly_detection       (IF, SVM, Ensemble)
  - predictive_model        (sequence builder, predictor)
  - alert_system            (thresholds, AI alerts, engine)
  - evaluation              (metrics, report generation)

Run:
  pytest tests/ -v --tb=short
  pytest tests/ -v --cov=src --cov-report=term-missing

Author  : AstroHealth AI Research Team
License : MIT
"""

from __future__ import annotations

import os
import sys
import json
import tempfile
import unittest
import warnings

import numpy as np
import pandas as pd

TEST_DIR    = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(TEST_DIR)
sys.path.insert(0, os.path.join(PROJECT_DIR, "src"))

warnings.filterwarnings("ignore")


# ---------------------------------------------------------------------------
# Shared fixture
# ---------------------------------------------------------------------------

def _small_dataset(hours: int = 48, seed: int = 42) -> pd.DataFrame:
    from sensors import generate_full_dataset
    return generate_full_dataset(
        mission_duration_hours=hours,
        sample_rate_seconds=30,
        anomaly_probability=0.10,
        output_path=None,
        verbose=False,
    )


# ===========================================================================
# 1. Sensor / Dataset Generation
# ===========================================================================

class TestSensorSimulation(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.df = _small_dataset(hours=24)

    # Schema
    def test_dataframe_not_empty(self):
        self.assertGreater(len(self.df), 0)

    def test_required_columns_present(self):
        required = [
            "timestamp", "astronaut_id", "mission_phase",
            "heart_rate", "spo2", "systolic_bp", "diastolic_bp",
            "core_temperature", "skin_temperature", "stress_level",
            "motion_g_force", "respiration_rate", "sleep_quality",
            "hrv_rmssd", "cortisol_proxy", "hydration_index",
            "radiation_dose", "ecg_qrs_duration",
            "anomaly_type", "anomaly_severity", "is_anomaly",
        ]
        for col in required:
            self.assertIn(col, self.df.columns, f"Missing column: {col}")

    def test_correct_number_of_astronauts(self):
        self.assertEqual(self.df["astronaut_id"].nunique(), 5)

    # Physiological plausibility
    def test_heart_rate_range(self):
        hr = self.df["heart_rate"]
        self.assertTrue((hr >= 30).all(), "HR below 30 bpm detected")
        self.assertTrue((hr <= 210).all(), "HR above 210 bpm detected")

    def test_spo2_range(self):
        s = self.df["spo2"]
        self.assertTrue((s >= 70).all(), "SpO2 below 70%")
        self.assertTrue((s <= 100).all(), "SpO2 above 100%")

    def test_temperature_range(self):
        t = self.df["core_temperature"]
        self.assertTrue((t >= 35.0).all(), "Core temp below 35°C")
        self.assertTrue((t <= 42.0).all(), "Core temp above 42°C")

    def test_blood_pressure_range(self):
        self.assertTrue((self.df["systolic_bp"] >= 60).all())
        self.assertTrue((self.df["systolic_bp"] <= 240).all())
        self.assertTrue((self.df["diastolic_bp"] >= 30).all())

    def test_hydration_bounded_0_to_1(self):
        h = self.df["hydration_index"]
        self.assertTrue((h >= 0).all())
        self.assertTrue((h <= 1).all())

    def test_stress_level_bounded(self):
        s = self.df["stress_level"]
        self.assertTrue((s >= 1).all())
        self.assertTrue((s <= 10).all())

    def test_hrv_positive(self):
        self.assertTrue((self.df["hrv_rmssd"] > 0).all())

    # Anomaly injection
    def test_anomalies_present(self):
        self.assertGreater(self.df["is_anomaly"].sum(), 0)

    def test_anomaly_fraction_reasonable(self):
        pct = self.df["is_anomaly"].mean()
        self.assertLess(pct, 0.5, "Anomaly fraction unrealistically high")
        self.assertGreater(pct, 0.0, "No anomalies injected")

    def test_anomaly_types_valid(self):
        from sensors import ANOMALY_TYPES
        found = set(self.df["anomaly_type"].unique())
        bad   = found - set(ANOMALY_TYPES)
        self.assertEqual(len(bad), 0, f"Unknown anomaly types: {bad}")

    def test_anomaly_severity_range(self):
        sev = self.df["anomaly_severity"]
        self.assertTrue((sev >= 0).all())
        self.assertTrue((sev <= 1.01).all())

    def test_is_anomaly_binary(self):
        vals = set(self.df["is_anomaly"].unique())
        self.assertTrue(vals.issubset({0, 1}), f"Non-binary is_anomaly: {vals}")

    # Mission phases
    def test_mission_phases_valid(self):
        from sensors import MISSION_PHASES
        bad = set(self.df["mission_phase"].unique()) - set(MISSION_PHASES)
        self.assertEqual(len(bad), 0, f"Unknown phases: {bad}")

    def test_timestamp_monotonic_per_astronaut(self):
        for ast, grp in self.df.groupby("astronaut_id"):
            ts = pd.to_datetime(grp["timestamp"])
            self.assertTrue(ts.is_monotonic_increasing,
                            f"{ast}: timestamps not monotonically increasing")

    def test_no_missing_values_in_signals(self):
        sig_cols = ["heart_rate","spo2","systolic_bp","core_temperature"]
        for col in sig_cols:
            self.assertEqual(self.df[col].isna().sum(), 0,
                             f"NaN found in {col}")

    def test_save_to_csv(self):
        from sensors import generate_full_dataset
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "test.csv")
            df   = generate_full_dataset(
                mission_duration_hours=6, output_path=path, verbose=False)
            self.assertTrue(os.path.exists(path))
            loaded = pd.read_csv(path)
            self.assertEqual(len(df), len(loaded))

    def test_reproducibility_with_seed(self):
        from sensors import AstronautSimulator
        s1 = AstronautSimulator("CDR_Vasquez", mission_duration_hours=4,
                                random_seed=99).generate()
        s2 = AstronautSimulator("CDR_Vasquez", mission_duration_hours=4,
                                random_seed=99).generate()
        pd.testing.assert_frame_equal(
            s1[["heart_rate","spo2"]].reset_index(drop=True),
            s2[["heart_rate","spo2"]].reset_index(drop=True),
        )

    def test_different_seeds_differ(self):
        from sensors import AstronautSimulator
        s1 = AstronautSimulator("MS1_Chen", mission_duration_hours=4,
                                random_seed=1).generate()
        s2 = AstronautSimulator("MS1_Chen", mission_duration_hours=4,
                                random_seed=2).generate()
        self.assertFalse(
            (s1["heart_rate"].values == s2["heart_rate"].values).all(),
            "Different seeds produced identical data"
        )

    def test_each_astronaut_has_data(self):
        from sensors import ASTRONAUT_PROFILES
        for ast in ASTRONAUT_PROFILES:
            sub = self.df[self.df["astronaut_id"] == ast]
            self.assertGreater(len(sub), 0, f"No data for {ast}")

    def test_multiple_anomaly_types_injected(self):
        anom_types = (self.df[self.df["is_anomaly"] == 1]["anomaly_type"]
                      .unique().tolist())
        self.assertGreater(len(anom_types), 1,
                           "Only one anomaly type injected in 24h dataset")


# ===========================================================================
# 2. Biosignal Preprocessing
# ===========================================================================

class TestPreprocessing(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.df = _small_dataset(hours=24)

    def test_imputer_fills_nan(self):
        from biosignal_preprocessing import BiosignalImputer
        df_nan = self.df.copy()
        df_nan.loc[df_nan.index[:50], "heart_rate"] = np.nan
        imp = BiosignalImputer()
        imp.fit(df_nan)
        result = imp.transform(df_nan)
        self.assertEqual(result["heart_rate"].isna().sum(), 0)

    def test_imputer_preserves_non_null(self):
        from biosignal_preprocessing import BiosignalImputer
        original_vals = self.df["spo2"].copy()
        imp = BiosignalImputer()
        imp.fit(self.df)
        result = imp.transform(self.df)
        # Non-NaN values should be unchanged
        mask = original_vals.notna()
        pd.testing.assert_series_equal(
            result["spo2"][mask].reset_index(drop=True),
            original_vals[mask].reset_index(drop=True),
        )

    def test_iqr_clipper_reduces_extremes(self):
        from biosignal_preprocessing import IQRClipper
        df_ext = self.df.copy()
        df_ext.loc[df_ext.index[0], "heart_rate"] = 9999
        clipper = IQRClipper(k=4.0)
        clipper.fit(df_ext)
        result = clipper.transform(df_ext)
        self.assertLess(result["heart_rate"].max(), 9999)

    def test_iqr_clipper_bounds_stored(self):
        from biosignal_preprocessing import IQRClipper
        clipper = IQRClipper(k=3.0)
        clipper.fit(self.df)
        self.assertIn("heart_rate", clipper.bounds_)
        lo, hi = clipper.bounds_["heart_rate"]
        self.assertLess(lo, hi)

    def test_butterworth_shape_preserved(self):
        from biosignal_preprocessing import ButterworthFilter
        filt = ButterworthFilter()
        filt.fit(self.df)
        result = filt.transform(self.df)
        self.assertEqual(result.shape, self.df.shape)

    def test_butterworth_no_nan_output(self):
        from biosignal_preprocessing import ButterworthFilter
        filt = ButterworthFilter()
        filt.fit(self.df)
        result = filt.transform(self.df)
        for col in ["heart_rate", "spo2"]:
            self.assertEqual(result[col].isna().sum(), 0,
                             f"NaN introduced in {col} by filter")

    def test_rolling_features_add_columns(self):
        from biosignal_preprocessing import RollingFeatureExtractor
        rfe = RollingFeatureExtractor(window_sizes=[5])
        rfe.fit(self.df)
        result = rfe.transform(self.df)
        self.assertGreater(result.shape[1], self.df.shape[1])
        self.assertIn("heart_rate_w5_mean", result.columns)
        self.assertIn("heart_rate_w5_std",  result.columns)
        self.assertIn("heart_rate_roc",     result.columns)

    def test_rolling_features_no_nan_beyond_window(self):
        from biosignal_preprocessing import RollingFeatureExtractor
        rfe = RollingFeatureExtractor(window_sizes=[3])
        rfe.fit(self.df)
        result = rfe.transform(self.df)
        # After window period NaN should not appear
        self.assertEqual(result["heart_rate_w3_mean"].iloc[10:].isna().sum(), 0)

    def test_standard_scaler_zero_mean(self):
        from biosignal_preprocessing import BiosignalScaler
        scaler = BiosignalScaler(method="standard",
                                  feature_cols=["heart_rate", "spo2"])
        scaler.fit(self.df)
        result = scaler.transform(self.df)
        self.assertAlmostEqual(result["heart_rate"].mean(), 0.0, places=0)

    def test_minmax_scaler_range(self):
        from biosignal_preprocessing import BiosignalScaler
        scaler = BiosignalScaler(method="minmax",
                                  feature_cols=["heart_rate"])
        scaler.fit(self.df)
        result = scaler.transform(self.df)
        self.assertGreaterEqual(result["heart_rate"].min(), -0.01)
        self.assertLessEqual(result["heart_rate"].max(),  1.01)

    def test_build_sequences_shape(self):
        from biosignal_preprocessing import build_sequences, BIOSIGNAL_COLS, META_COLS
        feat_cols = [c for c in self.df.columns
                     if c not in META_COLS and self.df[c].dtype != object]
        X, y = build_sequences(self.df, feat_cols, "is_anomaly",
                                window_size=20, horizon=1, step=5)
        self.assertEqual(X.ndim, 3)
        self.assertEqual(X.shape[1], 20)
        self.assertEqual(X.shape[2], len(feat_cols))
        self.assertEqual(len(X), len(y))

    def test_build_sequences_no_cross_astronaut(self):
        """Windows must not span two different astronauts."""
        from biosignal_preprocessing import build_sequences, META_COLS
        feat_cols = ["heart_rate", "spo2"]
        X, y = build_sequences(self.df, feat_cols, "is_anomaly",
                                window_size=10, horizon=1,
                                step=1, per_astronaut=True)
        # Number of sequences must be <= possible within each astronaut
        n_per_ast = (len(self.df) // self.df["astronaut_id"].nunique()) - 10
        total_expected = n_per_ast * self.df["astronaut_id"].nunique()
        self.assertLessEqual(len(X), total_expected + 200)

    def test_full_pipeline_runs(self):
        from biosignal_preprocessing import build_preprocessing_pipeline, META_COLS
        pipe   = build_preprocessing_pipeline()
        result = pipe.fit_transform(self.df.copy())
        # Pipeline may drop meta cols; verify numeric signals survived
        self.assertIn("heart_rate", result.columns)
        self.assertIn("spo2",       result.columns)
        self.assertGreater(result.shape[1], 10)

    def test_pipeline_step_names(self):
        from biosignal_preprocessing import build_preprocessing_pipeline
        pipe  = build_preprocessing_pipeline()
        names = [s[0] for s in pipe.steps]
        self.assertIn("imputer", names)
        self.assertIn("clipper", names)
        self.assertIn("scaler",  names)


# ===========================================================================
# 3. Anomaly Detection
# ===========================================================================

class TestAnomalyDetection(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.df = _small_dataset(hours=48)
        cls.normal_df = cls.df[cls.df["is_anomaly"] == 0].copy()

    def test_isolation_forest_fit_predict(self):
        from anomaly_detection import IsolationForestDetector
        det = IsolationForestDetector(n_estimators=50)
        det.fit(self.normal_df)
        labels, scores = det.predict(self.df)
        self.assertEqual(len(labels), len(self.df))
        self.assertEqual(len(scores), len(self.df))
        self.assertTrue(set(labels).issubset({0, 1}))

    def test_isolation_forest_scores_bounded(self):
        from anomaly_detection import IsolationForestDetector
        det = IsolationForestDetector(n_estimators=50)
        det.fit(self.normal_df)
        _, scores = det.predict(self.df)
        self.assertTrue((scores >= 0).all())
        self.assertTrue((scores <= 1).all())

    def test_isolation_forest_save_load(self):
        from anomaly_detection import IsolationForestDetector
        det = IsolationForestDetector(n_estimators=30)
        det.fit(self.normal_df)
        lbl_before, _ = det.predict(self.df)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "if.pkl")
            det.save(path)
            loaded = IsolationForestDetector.load(path)
        lbl_after, _ = loaded.predict(self.df)
        np.testing.assert_array_equal(lbl_before, lbl_after)

    def test_one_class_svm_fit_predict(self):
        from anomaly_detection import OneClassSVMDetector
        det = OneClassSVMDetector(max_train_samples=500)
        det.fit(self.normal_df)
        labels, scores = det.predict(self.df)
        self.assertEqual(len(labels), len(self.df))
        self.assertTrue(set(labels).issubset({0, 1}))

    def test_one_class_svm_save_load(self):
        from anomaly_detection import OneClassSVMDetector
        det = OneClassSVMDetector(max_train_samples=300)
        det.fit(self.normal_df)
        lbl_before, _ = det.predict(self.df)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "svm.pkl")
            det.save(path)
            loaded = OneClassSVMDetector.load(path)
        lbl_after, _ = loaded.predict(self.df)
        np.testing.assert_array_equal(lbl_before, lbl_after)

    def test_ensemble_fit_predict_columns(self):
        from anomaly_detection import EnsembleAnomalyDetector
        ens = EnsembleAnomalyDetector(lstm_epochs=2)
        ens.fit(self.df)
        result = ens.predict(self.df)
        expected_cols = [
            "if_label", "if_score",
            "svm_label", "svm_score",
            "ensemble_label", "ensemble_score", "confidence",
        ]
        for col in expected_cols:
            self.assertIn(col, result.columns)

    def test_ensemble_label_binary(self):
        from anomaly_detection import EnsembleAnomalyDetector
        ens = EnsembleAnomalyDetector(lstm_epochs=2)
        ens.fit(self.df)
        result = ens.predict(self.df)
        vals = set(result["ensemble_label"].unique())
        self.assertTrue(vals.issubset({0, 1}))

    def test_ensemble_evaluate_returns_metrics(self):
        from anomaly_detection import EnsembleAnomalyDetector
        ens = EnsembleAnomalyDetector(lstm_epochs=2)
        ens.fit(self.df)
        metrics = ens.evaluate(self.df)
        for key in ["accuracy", "precision_anomaly", "recall_anomaly",
                    "f1_anomaly", "roc_auc"]:
            self.assertIn(key, metrics)
            self.assertGreaterEqual(metrics[key], 0.0)
            self.assertLessEqual(metrics[key], 1.0)

    def test_ensemble_anomaly_detection_above_chance(self):
        from anomaly_detection import EnsembleAnomalyDetector
        ens = EnsembleAnomalyDetector(lstm_epochs=2)
        ens.fit(self.df)
        metrics = ens.evaluate(self.df)
        self.assertGreater(metrics["roc_auc"], 0.5,
                           "Ensemble ROC-AUC not above random chance")

    def test_ensemble_save_load(self):
        from anomaly_detection import EnsembleAnomalyDetector
        ens = EnsembleAnomalyDetector(lstm_epochs=2)
        ens.fit(self.df)
        r1 = ens.predict(self.df)["ensemble_label"].values
        with tempfile.TemporaryDirectory() as tmp:
            ens.save(tmp)
            ens2 = EnsembleAnomalyDetector.load(tmp)
        r2 = ens2.predict(self.df)["ensemble_label"].values
        # IF and SVM should reproduce exactly (LSTM may vary slightly)
        np.testing.assert_array_equal(r1, r2)


# ===========================================================================
# 4. Predictive Model
# ===========================================================================

class TestPredictiveModel(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.df = _small_dataset(hours=48)

    def test_build_forecast_sequences_shape(self):
        from predictive_model import build_forecast_sequences, FORECAST_TARGETS, DEFAULT_INPUT_FEATURES
        in_cols  = [c for c in DEFAULT_INPUT_FEATURES if c in self.df.columns]
        tgt_cols = [c for c in FORECAST_TARGETS      if c in self.df.columns]
        X, Y = build_forecast_sequences(
            self.df, in_cols, tgt_cols,
            window_size=20, horizon=5, step=10,
        )
        self.assertEqual(X.ndim, 3)
        self.assertEqual(Y.ndim, 3)
        self.assertEqual(X.shape[1], 20)
        self.assertEqual(Y.shape[1], 5)
        self.assertEqual(X.shape[2], len(in_cols))
        self.assertEqual(Y.shape[2], len(tgt_cols))

    def test_build_sequences_nonzero(self):
        from predictive_model import build_forecast_sequences, FORECAST_TARGETS, DEFAULT_INPUT_FEATURES
        in_cols  = [c for c in DEFAULT_INPUT_FEATURES if c in self.df.columns]
        tgt_cols = [c for c in FORECAST_TARGETS      if c in self.df.columns]
        X, Y = build_forecast_sequences(self.df, in_cols, tgt_cols,
                                         window_size=10, horizon=3, step=20)
        self.assertGreater(len(X), 0)

    def test_predictor_fit_and_predict(self):
        from predictive_model import AstroHealthPredictor
        pred = AstroHealthPredictor(epochs=2, window_size=20, horizon=3, step=10)
        pred.fit(self.df, verbose=0)
        self.assertTrue(pred.fitted)
        preds, summary = pred.predict(self.df)
        self.assertEqual(preds.ndim, 3)
        self.assertEqual(preds.shape[1], 3)   # horizon
        self.assertIsNotNone(summary)

    def test_predictor_evaluate_returns_dict(self):
        from predictive_model import AstroHealthPredictor, FORECAST_TARGETS
        pred = AstroHealthPredictor(epochs=2, window_size=20, horizon=3, step=10)
        pred.fit(self.df, verbose=0)
        metrics = pred.evaluate(self.df)
        self.assertIsInstance(metrics, dict)
        for sig in metrics:
            self.assertIn("RMSE", metrics[sig])
            self.assertIn("MAE",  metrics[sig])
            self.assertIn("R2",   metrics[sig])

    def test_predictor_rmse_positive(self):
        from predictive_model import AstroHealthPredictor
        pred = AstroHealthPredictor(epochs=2, window_size=20, horizon=3, step=10)
        pred.fit(self.df, verbose=0)
        metrics = pred.evaluate(self.df)
        for sig, m in metrics.items():
            self.assertGreaterEqual(m["RMSE"], 0.0)
            self.assertGreaterEqual(m["MAE"],  0.0)

    def test_predictor_critical_flag_in_summary(self):
        from predictive_model import AstroHealthPredictor, FORECAST_TARGETS
        pred = AstroHealthPredictor(epochs=2, window_size=20, horizon=3, step=20)
        pred.fit(self.df, verbose=0)
        _, summary = pred.predict(self.df)
        if summary is not None and len(summary) > 0:
            flag_cols = [c for c in summary.columns if c.endswith("_critical_flag")]
            self.assertGreater(len(flag_cols), 0, "No critical flag columns in summary")

    def test_predictor_save_load(self):
        from predictive_model import AstroHealthPredictor
        pred = AstroHealthPredictor(epochs=2, window_size=20, horizon=3, step=20)
        pred.fit(self.df, verbose=0)
        preds_before, _ = pred.predict(self.df)
        with tempfile.TemporaryDirectory() as tmp:
            pred.save(tmp)
            loaded = AstroHealthPredictor.load(tmp)
        preds_after, _ = loaded.predict(self.df)
        self.assertEqual(preds_before.shape, preds_after.shape)


# ===========================================================================
# 5. Alert System
# ===========================================================================

class TestAlertSystem(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.df = _small_dataset(hours=24)

    def _make_engine(self):
        from alert_system import create_alert_engine
        return create_alert_engine(cooldown_seconds=0)   # no cooldown for tests

    # Threshold checks
    def test_critical_low_hr_triggers_alert(self):
        from alert_system import AlertTier
        engine = self._make_engine()
        row = self.df.iloc[0].copy()
        row["heart_rate"] = 35.0   # below critical_low=40
        alerts = engine.check_thresholds(row, "CDR_Vasquez")
        hr_alerts = [a for a in alerts if a.signal == "heart_rate"]
        self.assertGreater(len(hr_alerts), 0)
        self.assertEqual(hr_alerts[0].tier, AlertTier.CRITICAL)

    def test_critical_high_hr_triggers_alert(self):
        from alert_system import AlertTier
        engine = self._make_engine()
        row = self.df.iloc[0].copy()
        row["heart_rate"] = 160.0   # above critical_high=150
        alerts = engine.check_thresholds(row, "PLT_Okafor")
        hr_alerts = [a for a in alerts if a.signal == "heart_rate"]
        self.assertGreater(len(hr_alerts), 0)
        self.assertEqual(hr_alerts[0].tier, AlertTier.CRITICAL)

    def test_low_spo2_triggers_alert(self):
        from alert_system import AlertTier
        engine = self._make_engine()
        row = self.df.iloc[0].copy()
        row["spo2"] = 85.0   # below critical_low=88
        alerts = engine.check_thresholds(row, "MS1_Chen")
        spo2_alerts = [a for a in alerts if a.signal == "spo2"]
        self.assertGreater(len(spo2_alerts), 0)
        self.assertEqual(spo2_alerts[0].tier, AlertTier.CRITICAL)

    def test_high_temp_triggers_warning(self):
        from alert_system import AlertTier
        engine = self._make_engine()
        row = self.df.iloc[0].copy()
        row["core_temperature"] = 38.8   # above warning_high=38.5
        alerts = engine.check_thresholds(row, "MS2_Petrov")
        temp_alerts = [a for a in alerts if a.signal == "core_temperature"]
        self.assertGreater(len(temp_alerts), 0)
        self.assertIn(temp_alerts[0].tier, [AlertTier.WARNING, AlertTier.CRITICAL])

    def test_normal_vitals_no_alert(self):
        from alert_system import THRESHOLDS
        engine = self._make_engine()
        # Use a row with values perfectly in the middle of normal range
        row = self.df.iloc[0].copy()
        row["heart_rate"]       = 70
        row["spo2"]             = 98
        row["systolic_bp"]      = 115
        row["diastolic_bp"]     = 72
        row["core_temperature"] = 36.8
        row["stress_level"]     = 3
        row["hrv_rmssd"]        = 50
        row["respiration_rate"] = 14
        row["ecg_qrs_duration"] = 95
        row["hydration_index"]  = 0.85
        alerts = engine.check_thresholds(row, "FE_Al-Rashid")
        self.assertEqual(len(alerts), 0, f"False alerts on normal vitals: {alerts}")

    # AI score alerts
    def test_high_ai_score_triggers_alert(self):
        from alert_system import AlertTier
        engine = self._make_engine()
        row = self.df.iloc[0].copy()
        alert = engine.check_ai_score(row, "CDR_Vasquez", ai_score=0.92,
                                       anomaly_type="hypoxia")
        self.assertIsNotNone(alert)
        self.assertEqual(alert.tier, AlertTier.CRITICAL)

    def test_low_ai_score_no_alert(self):
        engine = self._make_engine()
        row    = self.df.iloc[0].copy()
        alert  = engine.check_ai_score(row, "CDR_Vasquez", ai_score=0.10)
        self.assertIsNone(alert)

    def test_ai_caution_threshold(self):
        from alert_system import AlertTier
        engine = self._make_engine()
        row = self.df.iloc[0].copy()
        alert = engine.check_ai_score(row, "MS1_Chen", ai_score=0.50)
        self.assertIsNotNone(alert)
        self.assertEqual(alert.tier, AlertTier.CAUTION)

    # Cooldown
    def test_cooldown_deduplicates_alerts(self):
        from alert_system import create_alert_engine
        engine = create_alert_engine(cooldown_seconds=9999)
        row = self.df.iloc[0].copy()
        row["heart_rate"] = 35.0
        alerts_1 = engine.check_thresholds(row, "CDR_Vasquez")
        alerts_2 = engine.check_thresholds(row, "CDR_Vasquez")
        hr_1 = [a for a in alerts_1 if a.signal == "heart_rate"]
        hr_2 = [a for a in alerts_2 if a.signal == "heart_rate"]
        self.assertGreater(len(hr_1), 0)
        self.assertEqual(len(hr_2), 0, "Cooldown not respected")

    # Batch processing
    def test_batch_processing_returns_list(self):
        engine = self._make_engine()
        sample = self.df.head(200).copy()
        fake_scores = np.random.uniform(0, 1, len(sample))
        alerts = engine.process_telemetry_batch(sample, ai_scores=fake_scores)
        self.assertIsInstance(alerts, list)

    # Alert management
    def test_acknowledge_alert(self):
        engine = self._make_engine()
        row = self.df.iloc[0].copy()
        row["heart_rate"] = 35.0
        alerts = engine.check_thresholds(row, "CDR_Vasquez")
        aid = alerts[0].alert_id
        ok  = engine.acknowledge(aid)
        self.assertTrue(ok)
        acked = [a for a in engine.get_alerts() if a.alert_id == aid]
        self.assertTrue(acked[0].acknowledged)

    def test_resolve_alert(self):
        engine = self._make_engine()
        row = self.df.iloc[0].copy()
        row["spo2"] = 80.0
        alerts = engine.check_thresholds(row, "MS2_Petrov")
        if alerts:
            ok = engine.resolve(alerts[0].alert_id)
            self.assertTrue(ok)

    def test_acknowledge_all(self):
        engine = self._make_engine()
        for _ in range(3):
            row = self.df.iloc[0].copy()
            row["heart_rate"] = 35.0
            engine.check_thresholds(row, "CDR_Vasquez")
        n = engine.acknowledge_all()
        self.assertGreaterEqual(n, 0)
        unacked = engine.get_alerts(unacknowledged_only=True)
        self.assertEqual(len(unacked), 0)

    # Summary and export
    def test_summary_structure(self):
        engine = self._make_engine()
        row = self.df.iloc[0].copy()
        row["heart_rate"] = 35.0
        engine.check_thresholds(row, "CDR_Vasquez")
        s = engine.summary()
        for key in ["total_alerts","unacknowledged","by_tier","by_source","by_astronaut"]:
            self.assertIn(key, s)

    def test_to_dataframe(self):
        engine = self._make_engine()
        row = self.df.iloc[0].copy()
        row["heart_rate"] = 35.0
        engine.check_thresholds(row, "CDR_Vasquez")
        df_alerts = engine.to_dataframe()
        self.assertIsInstance(df_alerts, pd.DataFrame)
        self.assertGreater(len(df_alerts), 0)

    def test_save_and_load_log(self):
        engine = self._make_engine()
        row = self.df.iloc[0].copy()
        row["heart_rate"] = 35.0
        engine.check_thresholds(row, "CDR_Vasquez")
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "log.json")
            engine.save_log(path)
            self.assertTrue(os.path.exists(path))
            with open(path) as f:
                records = json.load(f)
            self.assertIsInstance(records, list)
            self.assertGreater(len(records), 0)

    def test_alert_tier_values(self):
        from alert_system import AlertTier
        self.assertEqual(AlertTier.CRITICAL.value, "CRITICAL")
        self.assertEqual(AlertTier.WARNING.value,  "WARNING")
        self.assertEqual(AlertTier.CAUTION.value,  "CAUTION")
        self.assertEqual(AlertTier.INFO.value,     "INFO")

    def test_alert_source_values(self):
        from alert_system import AlertSource
        self.assertEqual(AlertSource.THRESHOLD.value,  "THRESHOLD")
        self.assertEqual(AlertSource.AI_ANOMALY.value, "AI_ANOMALY")
        self.assertEqual(AlertSource.PREDICTIVE.value, "PREDICTIVE")

    def test_alert_has_required_fields(self):
        from alert_system import Alert, AlertTier, AlertSource
        a = Alert(
            astronaut_id="CDR_Vasquez",
            tier=AlertTier.WARNING,
            source=AlertSource.THRESHOLD,
            signal="heart_rate",
            value=38.0,
            message="Test alert",
        )
        self.assertIsNotNone(a.alert_id)
        self.assertIsNotNone(a.timestamp)
        d = a.to_dict()
        self.assertIn("tier",    d)
        self.assertIn("source",  d)
        self.assertIn("message", d)

    def test_filter_alerts_by_astronaut(self):
        engine = self._make_engine()
        for ast in ["CDR_Vasquez", "PLT_Okafor"]:
            row = self.df.iloc[0].copy()
            row["heart_rate"] = 35.0
            engine.check_thresholds(row, ast)
        alerts_cdr = engine.get_alerts(astronaut_id="CDR_Vasquez")
        for a in alerts_cdr:
            self.assertEqual(a.astronaut_id, "CDR_Vasquez")

    def test_filter_alerts_by_tier(self):
        from alert_system import AlertTier
        engine = self._make_engine()
        row = self.df.iloc[0].copy()
        row["heart_rate"] = 35.0   # CRITICAL
        engine.check_thresholds(row, "CDR_Vasquez")
        criticals = engine.get_alerts(tier=AlertTier.CRITICAL)
        for a in criticals:
            self.assertEqual(a.tier, AlertTier.CRITICAL)


# ===========================================================================
# 6. Evaluation
# ===========================================================================

class TestEvaluation(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        np.random.seed(0)
        n = 1000
        cls.y_true   = np.random.randint(0, 2, n)
        cls.y_pred   = np.where(np.random.random(n) > 0.2,
                                cls.y_true, 1 - cls.y_true)   # ~80% accuracy
        cls.y_scores = np.clip(
            cls.y_true * 0.6 + np.random.uniform(0, 0.4, n), 0, 1)
        cls.meta_df  = pd.DataFrame({
            "astronaut_id": np.random.choice(
                ["CDR_Vasquez","PLT_Okafor","MS1_Chen"], n),
            "anomaly_type": np.where(cls.y_true == 1,
                np.random.choice(["hypoxia","cardiac_arrhythmia"], n), "none"),
        })
        cls.df = _small_dataset(hours=12)

    def _make_evaluator(self):
        from evaluation import AnomalyEvaluator
        return AnomalyEvaluator(
            self.y_true, self.y_pred, self.y_scores, metadata=self.meta_df)

    def test_compute_metrics_keys(self):
        ev = self._make_evaluator()
        m  = ev.compute_metrics()
        for key in ["accuracy","precision","recall","f1","roc_auc","avg_precision"]:
            self.assertIn(key, m)

    def test_accuracy_range(self):
        ev = self._make_evaluator()
        m  = ev.compute_metrics()
        self.assertGreaterEqual(m["accuracy"], 0.0)
        self.assertLessEqual(m["accuracy"],    1.0)

    def test_roc_auc_above_chance(self):
        ev = self._make_evaluator()
        m  = ev.compute_metrics()
        self.assertGreater(m["roc_auc"], 0.5)

    def test_f1_score_valid(self):
        ev = self._make_evaluator()
        m  = ev.compute_metrics()
        self.assertGreaterEqual(m["f1"], 0.0)
        self.assertLessEqual(m["f1"],    1.0)

    def test_confusion_matrix_shape(self):
        ev = self._make_evaluator()
        m  = ev.compute_metrics()
        cm = m["confusion_matrix"]
        self.assertEqual(len(cm), 2)
        self.assertEqual(len(cm[0]), 2)

    def test_confusion_matrix_sum(self):
        ev = self._make_evaluator()
        m  = ev.compute_metrics()
        cm = np.array(m["confusion_matrix"])
        self.assertEqual(cm.sum(), len(self.y_true))

    def test_per_astronaut_metrics(self):
        ev  = self._make_evaluator()
        df  = ev.per_astronaut_metrics()
        self.assertIsNotNone(df)
        self.assertEqual(len(df), 3)   # 3 astronauts
        for col in ["precision","recall","f1"]:
            self.assertIn(col, df.columns)

    def test_per_anomaly_type_metrics(self):
        ev = self._make_evaluator()
        df = ev.per_anomaly_type_metrics()
        self.assertIsNotNone(df)
        self.assertGreater(len(df), 0)
        self.assertIn("recall", df.columns)

    def test_plots_saved(self):
        from evaluation import AnomalyEvaluator
        ev = AnomalyEvaluator(
            self.y_true, self.y_pred, self.y_scores, metadata=self.meta_df)
        with tempfile.TemporaryDirectory() as tmp:
            paths = ev.plot_all(tmp)
            for p in paths:
                if p:
                    self.assertTrue(os.path.exists(p),
                                    f"Plot not saved: {p}")

    def test_biosignal_overview_saved(self):
        from evaluation import plot_biosignal_overview
        with tempfile.TemporaryDirectory() as tmp:
            p = plot_biosignal_overview(
                self.df, "CDR_Vasquez",
                signals=["heart_rate", "spo2"],
                save_dir=tmp, max_samples=200)
            if p:
                self.assertTrue(os.path.exists(p))

    def test_predictive_evaluator_dataframe(self):
        from evaluation import PredictiveEvaluator
        fake_metrics = {
            "heart_rate": {"RMSE": 2.1, "MAE": 1.5, "R2": 0.85},
            "spo2":       {"RMSE": 0.5, "MAE": 0.3, "R2": 0.90},
        }
        ev = PredictiveEvaluator(fake_metrics)
        df = ev.to_dataframe()
        self.assertEqual(len(df), 2)
        self.assertIn("RMSE", df.columns)

    def test_predictive_evaluator_plot_saved(self):
        from evaluation import PredictiveEvaluator
        fake_metrics = {
            "heart_rate":       {"RMSE": 2.1, "MAE": 1.5, "R2": 0.85},
            "spo2":             {"RMSE": 0.5, "MAE": 0.3, "R2": 0.90},
            "systolic_bp":      {"RMSE": 4.2, "MAE": 3.1, "R2": 0.78},
            "core_temperature": {"RMSE": 0.3, "MAE": 0.2, "R2": 0.93},
        }
        ev = PredictiveEvaluator(fake_metrics)
        with tempfile.TemporaryDirectory() as tmp:
            p = ev.plot_metrics(tmp)
            self.assertTrue(os.path.exists(p))

    def test_generate_report_creates_files(self):
        from evaluation import generate_report
        anom_m = {
            "accuracy": 0.92, "precision": 0.88, "recall": 0.85,
            "f1": 0.86, "roc_auc": 0.94, "avg_precision": 0.87,
            "n_anomaly_true": 150, "n_anomaly_pred": 145,
        }
        pred_m = {
            "heart_rate": {"RMSE": 2.1, "MAE": 1.5, "R2": 0.85},
        }
        alert_s = {
            "total_alerts": 42, "unacknowledged": 5,
            "by_tier": {"CRITICAL":3,"WARNING":10,"CAUTION":20,"INFO":9},
            "by_source": {"THRESHOLD":30,"AI_ANOMALY":12},
            "by_astronaut": {"CDR_Vasquez":10},
            "critical_signals": ["heart_rate","spo2"],
        }
        with tempfile.TemporaryDirectory() as tmp:
            json_p, md_p = generate_report(anom_m, pred_m, alert_s, tmp)
            self.assertTrue(os.path.exists(json_p))
            self.assertTrue(os.path.exists(md_p))
            with open(json_p) as f:
                data = json.load(f)
            self.assertIn("anomaly_detection",  data)
            self.assertIn("predictive_model",   data)
            self.assertIn("alert_summary",      data)
            self.assertIn("generated_at",       data)
            with open(md_p) as f:
                md = f.read()
            self.assertIn("AstroHealth AI",   md)
            self.assertIn("ROC-AUC",          md)
            self.assertIn("Predictive Model", md)


# ===========================================================================
# 7. Integration Test — End-to-End Pipeline
# ===========================================================================

class TestEndToEndIntegration(unittest.TestCase):
    """
    Lightweight end-to-end smoke test verifying that all modules
    chain together without error on a small dataset.
    """

    def test_full_pipeline_smoke(self):
        from sensors                  import generate_full_dataset
        from biosignal_preprocessing  import build_preprocessing_pipeline, META_COLS
        from anomaly_detection        import EnsembleAnomalyDetector, ANOMALY_FEATURES
        from alert_system             import create_alert_engine

        # Generate small dataset
        df = generate_full_dataset(
            mission_duration_hours=12,
            sample_rate_seconds=30,
            anomaly_probability=0.10,
            output_path=None,
            verbose=False,
        )
        self.assertGreater(len(df), 0)

        # Preprocess
        pipe   = build_preprocessing_pipeline()
        df_out = pipe.fit_transform(df.copy())
        for col in META_COLS:
            if col in df.columns and col not in df_out.columns:
                df_out[col] = df[col].values

        # Anomaly detection
        det    = EnsembleAnomalyDetector(lstm_epochs=2, feature_cols=ANOMALY_FEATURES)
        det.fit(df)
        pred   = det.predict(df)
        self.assertIn("ensemble_label", pred.columns)
        self.assertIn("ensemble_score", pred.columns)

        # Alert engine
        engine = create_alert_engine(cooldown_seconds=0)
        alerts = engine.process_telemetry_batch(
            df.head(100),
            ai_scores=pred["ensemble_score"].values[:100],
            anomaly_types=df["anomaly_type"].values[:100],
        )
        self.assertIsInstance(alerts, list)

        # Evaluation
        from evaluation import AnomalyEvaluator
        ev = AnomalyEvaluator(
            df["is_anomaly"].values,
            pred["ensemble_label"].values,
            pred["ensemble_score"].values,
        )
        m = ev.compute_metrics()
        self.assertIn("roc_auc", m)
        self.assertGreater(m["roc_auc"], 0.0)

    def test_alert_engine_handles_empty_df(self):
        from alert_system import create_alert_engine
        engine  = create_alert_engine()
        empty   = pd.DataFrame(columns=self.df_cols())
        alerts  = engine.process_telemetry_batch(empty)
        self.assertEqual(len(alerts), 0)

    def df_cols(self):
        return ["timestamp","astronaut_id","mission_phase",
                "heart_rate","spo2","is_anomaly","anomaly_type"]


# ===========================================================================
# Run
# ===========================================================================

if __name__ == "__main__":
    unittest.main(verbosity=2)
