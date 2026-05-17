"""
alert_system.py
===============
AstroHealth AI — Intelligent Alert & Notification System

Multi-tier alert architecture:
  TIER 1 — INFO     : Mild deviation, log only
  TIER 2 — CAUTION  : Moderate anomaly, notify crew
  TIER 3 — WARNING  : Significant risk, mission controller notification
  TIER 4 — CRITICAL : Immediate medical intervention required

Features:
  - Rule-based threshold checking (physiological limits)
  - AI-score threshold alerting (from ensemble detector)
  - Predictive pre-alerts (from LSTM forecaster)
  - Alert deduplication & cooldown management
  - Structured alert log with JSON export
  - Alert statistics & summary reporting

Author  : AstroHealth AI Research Team
License : MIT
"""

from __future__ import annotations

import json
import os
import uuid
from dataclasses import dataclass, field, asdict
from datetime import datetime, timedelta
from enum import Enum
from typing import Dict, List, Optional

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Alert Tier & Type
# ---------------------------------------------------------------------------

class AlertTier(str, Enum):
    INFO     = "INFO"
    CAUTION  = "CAUTION"
    WARNING  = "WARNING"
    CRITICAL = "CRITICAL"


class AlertSource(str, Enum):
    THRESHOLD  = "THRESHOLD"    # rule-based physiological limit
    AI_ANOMALY = "AI_ANOMALY"   # ensemble anomaly detector
    PREDICTIVE = "PREDICTIVE"   # LSTM forecaster pre-alert


TIER_COLORS = {
    AlertTier.INFO:     "#4FC3F7",   # light blue
    AlertTier.CAUTION:  "#FFD54F",   # amber
    AlertTier.WARNING:  "#FF8A65",   # orange
    AlertTier.CRITICAL: "#EF5350",   # red
}

TIER_PRIORITY = {
    AlertTier.INFO: 0,
    AlertTier.CAUTION: 1,
    AlertTier.WARNING: 2,
    AlertTier.CRITICAL: 3,
}


# ---------------------------------------------------------------------------
# Physiological Thresholds
# ---------------------------------------------------------------------------

THRESHOLDS: Dict[str, Dict] = {
    "heart_rate": {
        "critical_low": 40,   "warning_low": 50,
        "caution_low": 55,    "caution_high": 100,
        "warning_high": 120,  "critical_high": 150,
        "unit": "bpm",
    },
    "spo2": {
        "critical_low": 88,   "warning_low": 92,
        "caution_low": 94,    "caution_high": 101,
        "warning_high": 101,  "critical_high": 101,
        "unit": "%",
    },
    "systolic_bp": {
        "critical_low": 80,   "warning_low": 90,
        "caution_low": 100,   "caution_high": 140,
        "warning_high": 160,  "critical_high": 185,
        "unit": "mmHg",
    },
    "diastolic_bp": {
        "critical_low": 50,   "warning_low": 55,
        "caution_low": 60,    "caution_high": 90,
        "warning_high": 100,  "critical_high": 115,
        "unit": "mmHg",
    },
    "core_temperature": {
        "critical_low": 35.0, "warning_low": 35.8,
        "caution_low": 36.0,  "caution_high": 37.8,
        "warning_high": 38.5, "critical_high": 39.5,
        "unit": "°C",
    },
    "stress_level": {
        "critical_low": 0,    "warning_low": 0,
        "caution_low": 0,     "caution_high": 7,
        "warning_high": 8.5,  "critical_high": 9.5,
        "unit": "score",
    },
    "hrv_rmssd": {
        "critical_low": 8,    "warning_low": 15,
        "caution_low": 20,    "caution_high": 120,
        "warning_high": 150,  "critical_high": 200,
        "unit": "ms",
    },
    "respiration_rate": {
        "critical_low": 6,    "warning_low": 8,
        "caution_low": 10,    "caution_high": 25,
        "warning_high": 30,   "critical_high": 38,
        "unit": "br/min",
    },
    "ecg_qrs_duration": {
        "critical_low": 0,    "warning_low": 0,
        "caution_low": 0,     "caution_high": 120,
        "warning_high": 150,  "critical_high": 180,
        "unit": "ms",
    },
    "hydration_index": {
        "critical_low": 0.5,  "warning_low": 0.6,
        "caution_low": 0.7,   "caution_high": 1.0,
        "warning_high": 1.0,  "critical_high": 1.0,
        "unit": "index",
    },
}


# ---------------------------------------------------------------------------
# Alert Data Class
# ---------------------------------------------------------------------------

@dataclass
class Alert:
    alert_id:      str          = field(default_factory=lambda: str(uuid.uuid4())[:8])
    timestamp:     str          = field(default_factory=lambda: datetime.utcnow().isoformat())
    astronaut_id:  str          = ""
    tier:          AlertTier    = AlertTier.INFO
    source:        AlertSource  = AlertSource.THRESHOLD
    signal:        str          = ""
    value:         float        = 0.0
    threshold:     float        = 0.0
    message:       str          = ""
    mission_phase: str          = "unknown"
    ai_score:      float        = 0.0
    acknowledged:  bool         = False
    resolved:      bool         = False

    def to_dict(self) -> Dict:
        d = asdict(self)
        d["tier"]   = self.tier.value
        d["source"] = self.source.value
        return d

    @property
    def color(self) -> str:
        return TIER_COLORS[self.tier]

    @property
    def priority(self) -> int:
        return TIER_PRIORITY[self.tier]


# ---------------------------------------------------------------------------
# Alert Engine
# ---------------------------------------------------------------------------

class AlertEngine:
    """
    Core alert generation, deduplication, and management engine.

    Parameters
    ----------
    cooldown_seconds : int
        Minimum time between repeat alerts for same astronaut+signal.
    ai_score_thresholds : dict
        Maps AlertTier to minimum AI anomaly score.
    """

    def __init__(
        self,
        cooldown_seconds:    int = 300,
        ai_caution_score:    float = 0.40,
        ai_warning_score:    float = 0.65,
        ai_critical_score:   float = 0.85,
        predictive_horizon:  int   = 10,
    ):
        self.cooldown         = timedelta(seconds=cooldown_seconds)
        self.ai_thresholds    = {
            AlertTier.CAUTION:  ai_caution_score,
            AlertTier.WARNING:  ai_warning_score,
            AlertTier.CRITICAL: ai_critical_score,
        }
        self.predictive_horizon = predictive_horizon
        self._alert_log:     List[Alert] = []
        self._last_alert_ts: Dict[str, datetime] = {}   # key: "astronaut_id:signal"

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _cooldown_key(self, astronaut_id: str, signal: str) -> str:
        return f"{astronaut_id}:{signal}"

    def _is_cooldown_active(self, astronaut_id: str, signal: str) -> bool:
        key = self._cooldown_key(astronaut_id, signal)
        last = self._last_alert_ts.get(key)
        if last is None:
            return False
        return (datetime.utcnow() - last) < self.cooldown

    def _register_alert(self, alert: Alert) -> None:
        self._alert_log.append(alert)
        self._last_alert_ts[
            self._cooldown_key(alert.astronaut_id, alert.signal)
        ] = datetime.utcnow()

    def _tier_from_value(self, signal: str, value: float) -> Optional[AlertTier]:
        """Return the highest applicable tier for a given signal value."""
        if signal not in THRESHOLDS:
            return None
        t = THRESHOLDS[signal]
        if value <= t["critical_low"] or value >= t["critical_high"]:
            return AlertTier.CRITICAL
        if value <= t["warning_low"] or value >= t["warning_high"]:
            return AlertTier.WARNING
        if value <= t["caution_low"] or value >= t["caution_high"]:
            return AlertTier.CAUTION
        return None

    def _build_threshold_message(
        self, signal: str, value: float, tier: AlertTier, unit: str
    ) -> str:
        direction = "LOW" if value < THRESHOLDS[signal].get("caution_low", 0) else "HIGH"
        return (f"{tier.value} [{signal.upper()}] Value={value:.2f} {unit} "
                f"is {direction} — immediate assessment recommended.")

    # ------------------------------------------------------------------
    # Public alert generation methods
    # ------------------------------------------------------------------

    def check_thresholds(
        self,
        row: pd.Series,
        astronaut_id: str,
        mission_phase: str = "unknown",
    ) -> List[Alert]:
        """Check a single telemetry row against physiological thresholds."""
        generated = []
        for signal, t in THRESHOLDS.items():
            if signal not in row.index:
                continue
            value = float(row[signal])
            if pd.isna(value):
                continue
            tier = self._tier_from_value(signal, value)
            if tier is None:
                continue
            if self._is_cooldown_active(astronaut_id, signal):
                continue
            alert = Alert(
                astronaut_id=astronaut_id,
                tier=tier,
                source=AlertSource.THRESHOLD,
                signal=signal,
                value=round(value, 3),
                threshold=t.get(f"{'critical' if tier==AlertTier.CRITICAL else 'warning'}_high", 0),
                message=self._build_threshold_message(signal, value, tier, t["unit"]),
                mission_phase=mission_phase,
            )
            self._register_alert(alert)
            generated.append(alert)
        return generated

    # ------------------------------------------------------------------
    def check_ai_score(
        self,
        row: pd.Series,
        astronaut_id: str,
        ai_score: float,
        anomaly_type: str = "unknown",
        mission_phase: str = "unknown",
    ) -> Optional[Alert]:
        """Generate an alert if the ensemble AI anomaly score is high."""
        tier = None
        for t in [AlertTier.CRITICAL, AlertTier.WARNING, AlertTier.CAUTION]:
            if ai_score >= self.ai_thresholds[t]:
                tier = t
                break
        if tier is None:
            return None
        signal = "ai_anomaly_score"
        if self._is_cooldown_active(astronaut_id, signal):
            return None
        alert = Alert(
            astronaut_id=astronaut_id,
            tier=tier,
            source=AlertSource.AI_ANOMALY,
            signal=signal,
            value=round(ai_score, 4),
            threshold=self.ai_thresholds[tier],
            message=(f"{tier.value} [AI ANOMALY] {astronaut_id} — "
                     f"Ensemble score={ai_score:.3f} "
                     f"(type hint: {anomaly_type}). "
                     f"Multi-signal deviation detected."),
            mission_phase=mission_phase,
            ai_score=round(ai_score, 4),
        )
        self._register_alert(alert)
        return alert

    # ------------------------------------------------------------------
    def check_predictive(
        self,
        astronaut_id: str,
        forecast_summary: pd.Series,
        mission_phase: str = "unknown",
    ) -> List[Alert]:
        """
        Generate pre-alerts from LSTM forecast critical flags.

        forecast_summary must contain columns like:
            heart_rate_critical_flag, spo2_critical_flag, etc.
        """
        generated = []
        flag_cols = [c for c in forecast_summary.index if c.endswith("_critical_flag")]
        for col in flag_cols:
            if not forecast_summary[col]:
                continue
            signal = col.replace("_critical_flag", "")
            if self._is_cooldown_active(astronaut_id, f"pred_{signal}"):
                continue
            pred_mean = forecast_summary.get(f"{signal}_pred_mean", 0)
            alert = Alert(
                astronaut_id=astronaut_id,
                tier=AlertTier.WARNING,
                source=AlertSource.PREDICTIVE,
                signal=signal,
                value=round(float(pred_mean), 3),
                threshold=0.0,
                message=(f"PRE-ALERT [{signal.upper()}] {astronaut_id} — "
                         f"LSTM predicts critical value in next "
                         f"{self.predictive_horizon} steps "
                         f"(forecast mean={pred_mean:.2f}). "
                         f"Proactive assessment advised."),
                mission_phase=mission_phase,
            )
            self._register_alert(alert)
            generated.append(alert)
        return generated

    # ------------------------------------------------------------------
    # Batch processing
    # ------------------------------------------------------------------

    def process_telemetry_batch(
        self,
        df: pd.DataFrame,
        ai_scores: Optional[np.ndarray] = None,
        anomaly_types: Optional[np.ndarray] = None,
    ) -> List[Alert]:
        """
        Process a DataFrame of telemetry rows in batch.
        Returns all alerts generated.
        """
        all_alerts: List[Alert] = []
        for i, row in df.iterrows():
            ast = str(row.get("astronaut_id", "UNKNOWN"))
            phase = str(row.get("mission_phase", "unknown"))

            # Threshold alerts
            alerts = self.check_thresholds(row, ast, phase)
            all_alerts.extend(alerts)

            # AI score alerts
            if ai_scores is not None and i < len(ai_scores):
                atype = anomaly_types[i] if anomaly_types is not None else "unknown"
                a = self.check_ai_score(row, ast, float(ai_scores[i]), str(atype), phase)
                if a:
                    all_alerts.append(a)

        return all_alerts

    # ------------------------------------------------------------------
    # Log management
    # ------------------------------------------------------------------

    def get_alerts(
        self,
        astronaut_id: Optional[str] = None,
        tier: Optional[AlertTier] = None,
        since: Optional[datetime] = None,
        unacknowledged_only: bool = False,
    ) -> List[Alert]:
        filtered = self._alert_log
        if astronaut_id:
            filtered = [a for a in filtered if a.astronaut_id == astronaut_id]
        if tier:
            filtered = [a for a in filtered if a.tier == tier]
        if since:
            filtered = [a for a in filtered
                        if datetime.fromisoformat(a.timestamp) >= since]
        if unacknowledged_only:
            filtered = [a for a in filtered if not a.acknowledged]
        return sorted(filtered, key=lambda a: a.priority, reverse=True)

    def acknowledge(self, alert_id: str) -> bool:
        for a in self._alert_log:
            if a.alert_id == alert_id:
                a.acknowledged = True
                return True
        return False

    def resolve(self, alert_id: str) -> bool:
        for a in self._alert_log:
            if a.alert_id == alert_id:
                a.resolved = True
                return True
        return False

    def acknowledge_all(self) -> int:
        count = 0
        for a in self._alert_log:
            if not a.acknowledged:
                a.acknowledged = True
                count += 1
        return count

    # ------------------------------------------------------------------
    # Reporting
    # ------------------------------------------------------------------

    def summary(self) -> Dict:
        log = self._alert_log
        tier_counts = {t.value: sum(1 for a in log if a.tier == t) for t in AlertTier}
        source_counts = {s.value: sum(1 for a in log if a.source == s) for s in AlertSource}
        ast_counts: Dict[str, int] = {}
        for a in log:
            ast_counts[a.astronaut_id] = ast_counts.get(a.astronaut_id, 0) + 1

        return {
            "total_alerts":       len(log),
            "unacknowledged":     sum(1 for a in log if not a.acknowledged),
            "by_tier":            tier_counts,
            "by_source":          source_counts,
            "by_astronaut":       ast_counts,
            "critical_signals":   list({a.signal for a in log
                                        if a.tier == AlertTier.CRITICAL}),
        }

    def to_dataframe(self) -> pd.DataFrame:
        if not self._alert_log:
            return pd.DataFrame()
        return pd.DataFrame([a.to_dict() for a in self._alert_log])

    def save_log(self, path: str) -> None:
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
        records = [a.to_dict() for a in self._alert_log]
        with open(path, "w") as f:
            json.dump(records, f, indent=2)
        print(f"  [AlertEngine] Log saved → {path} ({len(records)} alerts)")

    def load_log(self, path: str) -> None:
        with open(path) as f:
            records = json.load(f)
        self._alert_log = []
        for r in records:
            a = Alert(**{k: v for k, v in r.items()
                         if k in Alert.__dataclass_fields__})
            a.tier   = AlertTier(r["tier"])
            a.source = AlertSource(r["source"])
            self._alert_log.append(a)

    def print_summary(self) -> None:
        s = self.summary()
        print("\n" + "=" * 55)
        print("  ASTROHEALTH AI — ALERT SYSTEM SUMMARY")
        print("=" * 55)
        print(f"  Total Alerts     : {s['total_alerts']}")
        print(f"  Unacknowledged   : {s['unacknowledged']}")
        print(f"  By Tier          : {s['by_tier']}")
        print(f"  By Source        : {s['by_source']}")
        print(f"  By Astronaut     :")
        for ast, cnt in s["by_astronaut"].items():
            print(f"      {ast:<22} {cnt}")
        if s["critical_signals"]:
            print(f"  Critical Signals : {', '.join(s['critical_signals'])}")
        print("=" * 55 + "\n")


# ---------------------------------------------------------------------------
# Convenience factory
# ---------------------------------------------------------------------------

def create_alert_engine(
    cooldown_seconds: int = 300,
    ai_caution: float = 0.40,
    ai_warning: float = 0.65,
    ai_critical: float = 0.85,
) -> AlertEngine:
    """Create a pre-configured AlertEngine instance."""
    return AlertEngine(
        cooldown_seconds=cooldown_seconds,
        ai_caution_score=ai_caution,
        ai_warning_score=ai_warning,
        ai_critical_score=ai_critical,
    )


# ---------------------------------------------------------------------------
# Quick self-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.dirname(__file__))
    from sensors import generate_full_dataset

    print("Generating test data (24 h)...")
    df = generate_full_dataset(mission_duration_hours=24, verbose=False)

    engine = create_alert_engine()
    fake_scores = np.random.beta(1, 10, len(df))          # mostly low, few high
    fake_scores[df["is_anomaly"] == 1] += 0.5             # bump for true anomalies
    fake_scores = np.clip(fake_scores, 0, 1)

    alerts = engine.process_telemetry_batch(
        df,
        ai_scores=fake_scores,
        anomaly_types=df["anomaly_type"].values,
    )
    engine.print_summary()

    log_path = "results/reports/alert_log_test.json"
    engine.save_log(log_path)
    print(f"  Generated {len(alerts)} alerts")
    print("✓ Alert system OK")
