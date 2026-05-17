"""
sensors.py
==========
AstroHealth AI — Sensor Simulation & Synthetic Dataset Generator

Generates realistic multi-astronaut biosignal time-series data with:
  - Normal physiological ranges calibrated to spaceflight literature
  - Injected anomalies: cardiac arrhythmia, hypoxia, hyperthermia,
    hypertensive crisis, acute stress, motion sickness, fatigue cascade
  - Circadian rhythm modeling
  - Mission-phase context (launch, orbit, EVA, re-entry, recovery)

Author  : AstroHealth AI Research Team
License : MIT
"""

from __future__ import annotations

import os
import random
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import warnings

warnings.filterwarnings("ignore")


# ---------------------------------------------------------------------------
# Constants & Physiological Baselines
# ---------------------------------------------------------------------------

MISSION_PHASES = ["pre_launch", "launch", "orbit_nominal", "EVA", "orbit_rest",
                  "exercise", "re_entry", "recovery"]

ANOMALY_TYPES = [
    "cardiac_arrhythmia",
    "hypoxia",
    "hyperthermia",
    "hypertensive_crisis",
    "acute_stress_response",
    "motion_sickness",
    "fatigue_cascade",
    "orthostatic_intolerance",
    "none",
]

# Normal ranges per NASA / ESA spaceflight medicine references
NORMAL_RANGES: Dict[str, Tuple[float, float]] = {
    "heart_rate":        (55, 90),       # bpm
    "ecg_qrs_duration":  (80, 110),      # ms
    "spo2":              (95, 100),      # %
    "systolic_bp":       (100, 130),     # mmHg
    "diastolic_bp":      (60, 85),       # mmHg
    "core_temperature":  (36.4, 37.4),   # °C
    "skin_temperature":  (33.0, 36.5),   # °C
    "stress_level":      (1, 4),         # 1-10 scale
    "motion_g_force":    (0.0, 0.15),    # g (microgravity + small perturbations)
    "respiration_rate":  (12, 20),       # breaths/min
    "sleep_quality":     (6, 9),         # 1-10 score (sampled per sleep period)
    "hrv_rmssd":         (30, 80),       # ms — heart rate variability
    "cortisol_proxy":    (10, 25),       # nmol/L proxy
    "hydration_index":   (0.75, 0.95),   # 0-1 normalised
    "radiation_dose":    (0.05, 0.8),    # mGy/day
}

# Per-astronaut personality: slight individual variation
ASTRONAUT_PROFILES = {
    "CDR_Vasquez":   {"hr_offset": -5,  "bp_offset": (-3, -2),  "temp_offset": 0.1},
    "PLT_Okafor":    {"hr_offset": +3,  "bp_offset": (+5, +3),  "temp_offset": -0.05},
    "MS1_Chen":      {"hr_offset":  0,  "bp_offset": (0, 0),    "temp_offset": 0.0},
    "MS2_Petrov":    {"hr_offset": -3,  "bp_offset": (-2, -1),  "temp_offset": 0.05},
    "FE_Al-Rashid":  {"hr_offset": +2,  "bp_offset": (+2, +1),  "temp_offset": -0.1},
}


# ---------------------------------------------------------------------------
# Helper utilities
# ---------------------------------------------------------------------------

def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def _circadian(t_hours: float, amplitude: float, phase_shift: float = 0.0) -> float:
    """Sinusoidal circadian modulation (24 h period)."""
    return amplitude * np.sin(2 * np.pi * (t_hours + phase_shift) / 24.0)


def _smooth_noise(length: int, scale: float, seed: Optional[int] = None) -> np.ndarray:
    """Low-frequency pink-ish noise via cumulative sum of white noise."""
    rng = np.random.default_rng(seed)
    white = rng.standard_normal(length)
    pink = np.cumsum(white) * 0.05
    pink -= pink.mean()
    pink = pink / (pink.std() + 1e-9) * scale
    return pink


# ---------------------------------------------------------------------------
# Anomaly injection functions
# ---------------------------------------------------------------------------

def _inject_cardiac_arrhythmia(segment: Dict[str, np.ndarray], idx: int, severity: float) -> None:
    """Sudden HR spike / dip, QRS widening, HRV suppression."""
    dur = min(30, len(segment["heart_rate"]) - idx)
    segment["heart_rate"][idx:idx+dur] += severity * 45
    segment["ecg_qrs_duration"][idx:idx+dur] += severity * 40
    segment["hrv_rmssd"][idx:idx+dur] -= severity * 20
    segment["stress_level"][idx:idx+dur] += severity * 3


def _inject_hypoxia(segment: Dict[str, np.ndarray], idx: int, severity: float) -> None:
    """SpO2 drop, compensatory HR rise, respiration rate increase."""
    dur = min(40, len(segment["spo2"]) - idx)
    segment["spo2"][idx:idx+dur] -= severity * 12
    segment["heart_rate"][idx:idx+dur] += severity * 25
    segment["respiration_rate"][idx:idx+dur] += severity * 10
    segment["stress_level"][idx:idx+dur] += severity * 2


def _inject_hyperthermia(segment: Dict[str, np.ndarray], idx: int, severity: float) -> None:
    """Core temperature rise, sweating (skin temp divergence), HR climb."""
    dur = min(60, len(segment["core_temperature"]) - idx)
    segment["core_temperature"][idx:idx+dur] += severity * 3.5
    segment["skin_temperature"][idx:idx+dur] += severity * 2.0
    segment["heart_rate"][idx:idx+dur] += severity * 20
    segment["hydration_index"][idx:idx+dur] -= severity * 0.15


def _inject_hypertensive_crisis(segment: Dict[str, np.ndarray], idx: int, severity: float) -> None:
    """Systolic/diastolic BP surge, HR moderate rise, stress spike."""
    dur = min(20, len(segment["systolic_bp"]) - idx)
    segment["systolic_bp"][idx:idx+dur] += severity * 60
    segment["diastolic_bp"][idx:idx+dur] += severity * 30
    segment["heart_rate"][idx:idx+dur] += severity * 15
    segment["stress_level"][idx:idx+dur] += severity * 4


def _inject_acute_stress(segment: Dict[str, np.ndarray], idx: int, severity: float) -> None:
    """Cortisol proxy surge, HR rise, HRV drop."""
    dur = min(50, len(segment["stress_level"]) - idx)
    segment["stress_level"][idx:idx+dur] += severity * 5
    segment["cortisol_proxy"][idx:idx+dur] += severity * 30
    segment["heart_rate"][idx:idx+dur] += severity * 18
    segment["hrv_rmssd"][idx:idx+dur] -= severity * 15


def _inject_motion_sickness(segment: Dict[str, np.ndarray], idx: int, severity: float) -> None:
    """HR variability, nausea proxy (BP fluctuation), respiration irregularity."""
    dur = min(45, len(segment["heart_rate"]) - idx)
    segment["heart_rate"][idx:idx+dur] += severity * 10 * np.sin(
        np.linspace(0, 4*np.pi, dur))
    segment["systolic_bp"][idx:idx+dur] -= severity * 15
    segment["respiration_rate"][idx:idx+dur] += severity * 5


def _inject_fatigue_cascade(segment: Dict[str, np.ndarray], idx: int, severity: float) -> None:
    """Gradual HR elevation, SpO2 slight drop, reduced HRV, sleep quality drop."""
    dur = min(80, len(segment["heart_rate"]) - idx)
    ramp = np.linspace(0, 1, dur)
    segment["heart_rate"][idx:idx+dur] += severity * 20 * ramp
    segment["spo2"][idx:idx+dur] -= severity * 4 * ramp
    segment["hrv_rmssd"][idx:idx+dur] -= severity * 18 * ramp
    segment["sleep_quality"][idx:idx+dur] -= severity * 3 * ramp


def _inject_orthostatic_intolerance(segment: Dict[str, np.ndarray], idx: int, severity: float) -> None:
    """BP drop on 'standing', compensatory HR surge (common post-microgravity)."""
    dur = min(25, len(segment["systolic_bp"]) - idx)
    segment["systolic_bp"][idx:idx+dur] -= severity * 30
    segment["diastolic_bp"][idx:idx+dur] -= severity * 20
    segment["heart_rate"][idx:idx+dur] += severity * 35


ANOMALY_INJECTORS = {
    "cardiac_arrhythmia":      _inject_cardiac_arrhythmia,
    "hypoxia":                 _inject_hypoxia,
    "hyperthermia":            _inject_hyperthermia,
    "hypertensive_crisis":     _inject_hypertensive_crisis,
    "acute_stress_response":   _inject_acute_stress,
    "motion_sickness":         _inject_motion_sickness,
    "fatigue_cascade":         _inject_fatigue_cascade,
    "orthostatic_intolerance": _inject_orthostatic_intolerance,
}


# ---------------------------------------------------------------------------
# Core Simulation Engine
# ---------------------------------------------------------------------------

@dataclass
class AstronautSimulator:
    """Simulates a single astronaut's biosignals over a mission duration."""

    astronaut_id: str
    mission_duration_hours: int = 720          # 30-day mission
    sample_rate_seconds: int = 30              # sample every 30 s
    anomaly_probability: float = 0.08          # prob of anomaly per window
    random_seed: Optional[int] = None
    profile: Dict = field(default_factory=dict)

    def __post_init__(self):
        self.rng = np.random.default_rng(self.random_seed)
        if not self.profile:
            self.profile = ASTRONAUT_PROFILES.get(
                self.astronaut_id,
                {"hr_offset": 0, "bp_offset": (0, 0), "temp_offset": 0.0}
            )
        self.n_samples = (self.mission_duration_hours * 3600) // self.sample_rate_seconds

    # ------------------------------------------------------------------
    def _mission_phase_at(self, hour: float) -> str:
        if hour < 2:         return "pre_launch"
        elif hour < 4:       return "launch"
        elif hour < 600:
            sub = hour % 24
            if sub < 8:      return "orbit_rest"
            elif sub < 10:   return "exercise"
            elif sub < 18:   return "orbit_nominal"
            else:            return "orbit_nominal"
        elif hour < 690:
            sub = (hour - 600) % 48
            if sub < 6:      return "EVA"
            else:            return "orbit_nominal"
        elif hour < 710:     return "re_entry"
        else:                return "recovery"

    # ------------------------------------------------------------------
    def _phase_modifiers(self, phase: str) -> Dict[str, float]:
        mods = {
            "pre_launch":     {"hr": 10, "stress": 2, "bp_sys": 5,  "bp_dia": 3},
            "launch":         {"hr": 35, "stress": 6, "bp_sys": 20, "bp_dia": 10},
            "orbit_nominal":  {"hr": 0,  "stress": 0, "bp_sys": 0,  "bp_dia": 0},
            "EVA":            {"hr": 25, "stress": 3, "bp_sys": 10, "bp_dia": 5},
            "orbit_rest":     {"hr":-8,  "stress":-1, "bp_sys":-5, "bp_dia":-3},
            "exercise":       {"hr": 45, "stress": 1, "bp_sys": 25, "bp_dia": 15},
            "re_entry":       {"hr": 30, "stress": 5, "bp_sys": 15, "bp_dia": 8},
            "recovery":       {"hr": 5,  "stress": 0, "bp_sys": 0,  "bp_dia": 0},
        }
        return mods.get(phase, {k: 0 for k in ["hr","stress","bp_sys","bp_dia"]})

    # ------------------------------------------------------------------
    def generate(self) -> pd.DataFrame:
        n = self.n_samples
        timestamps = [
            datetime(2027, 4, 12) + timedelta(seconds=i * self.sample_rate_seconds)
            for i in range(n)
        ]
        hours = np.array([i * self.sample_rate_seconds / 3600 for i in range(n)])

        # --- Base signals with circadian rhythm ---
        hr_base = 70 + self.profile["hr_offset"]
        sys_base = 115 + self.profile["bp_offset"][0]
        dia_base = 72 + self.profile["bp_offset"][1]
        temp_base = 36.8 + self.profile["temp_offset"]

        circ_hr   = _circadian(hours % 24, amplitude=6,  phase_shift=6)
        circ_temp = _circadian(hours % 24, amplitude=0.4, phase_shift=4)
        circ_bp   = _circadian(hours % 24, amplitude=5,  phase_shift=8)

        # Smooth baseline noise
        noise_hr   = _smooth_noise(n, 3.0,  seed=self.random_seed)
        noise_spo2 = _smooth_noise(n, 0.5,  seed=(self.random_seed or 0)+1)
        noise_temp = _smooth_noise(n, 0.1,  seed=(self.random_seed or 0)+2)
        noise_bp   = _smooth_noise(n, 4.0,  seed=(self.random_seed or 0)+3)

        # Phase-aware modifiers
        phases      = [self._mission_phase_at(h) for h in hours]
        hr_mods     = np.array([self._phase_modifiers(p)["hr"]     for p in phases])
        stress_mods = np.array([self._phase_modifiers(p)["stress"] for p in phases])
        bpsys_mods  = np.array([self._phase_modifiers(p)["bp_sys"] for p in phases])
        bpdia_mods  = np.array([self._phase_modifiers(p)["bp_dia"] for p in phases])

        # Compose signals
        seg: Dict[str, np.ndarray] = {
            "heart_rate":        hr_base + circ_hr + hr_mods + noise_hr,
            "ecg_qrs_duration":  95 + _smooth_noise(n, 4.0, (self.random_seed or 0)+4),
            "spo2":              97.5 + noise_spo2,
            "systolic_bp":       sys_base + circ_bp + bpsys_mods + noise_bp,
            "diastolic_bp":      dia_base + 0.5*circ_bp + bpdia_mods + 0.5*noise_bp,
            "core_temperature":  temp_base + circ_temp + noise_temp,
            "skin_temperature":  34.5 + 0.5*circ_temp + _smooth_noise(n, 0.3, (self.random_seed or 0)+5),
            "stress_level":      2.5 + stress_mods + _smooth_noise(n, 0.5, (self.random_seed or 0)+6),
            "motion_g_force":    0.05 + np.abs(_smooth_noise(n, 0.04, (self.random_seed or 0)+7)),
            "respiration_rate":  15 + 0.3*hr_mods + _smooth_noise(n, 1.0, (self.random_seed or 0)+8),
            "sleep_quality":     7.5 * np.ones(n) + _smooth_noise(n, 0.5, (self.random_seed or 0)+9),
            "hrv_rmssd":         55 - 0.3*hr_mods + _smooth_noise(n, 5.0, (self.random_seed or 0)+10),
            "cortisol_proxy":    15 + stress_mods*2 + _smooth_noise(n, 2.0, (self.random_seed or 0)+11),
            "hydration_index":   0.85 + _smooth_noise(n, 0.03, (self.random_seed or 0)+12),
            "radiation_dose":    0.3 + _smooth_noise(n, 0.05, (self.random_seed or 0)+13),
        }

        # --- Inject anomalies ---
        anomaly_labels = ["none"] * n
        severity_labels = np.zeros(n)
        window_size = 120   # inject checks every 120 samples (~1 hr)

        for w_start in range(0, n - window_size, window_size):
            if self.rng.random() < self.anomaly_probability:
                atype = self.rng.choice([t for t in ANOMALY_TYPES if t != "none"])
                inject_idx = w_start + self.rng.integers(0, window_size // 2)
                severity = float(self.rng.uniform(0.5, 1.0))
                injector = ANOMALY_INJECTORS.get(atype)
                if injector:
                    injector(seg, inject_idx, severity)
                    end = min(inject_idx + 80, n)
                    for i in range(inject_idx, end):
                        anomaly_labels[i] = atype
                        severity_labels[i] = round(severity, 3)

        # --- Clamp to plausible physiological bounds ---
        seg["heart_rate"]       = np.clip(seg["heart_rate"],       30, 210)
        seg["ecg_qrs_duration"] = np.clip(seg["ecg_qrs_duration"], 60, 200)
        seg["spo2"]             = np.clip(seg["spo2"],             70, 100)
        seg["systolic_bp"]      = np.clip(seg["systolic_bp"],      70, 220)
        seg["diastolic_bp"]     = np.clip(seg["diastolic_bp"],     40, 140)
        seg["core_temperature"] = np.clip(seg["core_temperature"], 35.0, 42.0)
        seg["skin_temperature"] = np.clip(seg["skin_temperature"], 28.0, 39.0)
        seg["stress_level"]     = np.clip(seg["stress_level"],     1, 10)
        seg["motion_g_force"]   = np.clip(seg["motion_g_force"],   0, 10)
        seg["respiration_rate"] = np.clip(seg["respiration_rate"], 6, 40)
        seg["sleep_quality"]    = np.clip(seg["sleep_quality"],    1, 10)
        seg["hrv_rmssd"]        = np.clip(seg["hrv_rmssd"],        5, 120)
        seg["cortisol_proxy"]   = np.clip(seg["cortisol_proxy"],   5, 80)
        seg["hydration_index"]  = np.clip(seg["hydration_index"],  0.4, 1.0)
        seg["radiation_dose"]   = np.clip(seg["radiation_dose"],   0.0, 5.0)

        # --- Assemble DataFrame ---
        df = pd.DataFrame({
            "timestamp":          timestamps,
            "astronaut_id":       self.astronaut_id,
            "mission_phase":      phases,
            **{k: np.round(v, 4) for k, v in seg.items()},
            "anomaly_type":       anomaly_labels,
            "anomaly_severity":   np.round(severity_labels, 3),
            "is_anomaly":         [0 if a == "none" else 1 for a in anomaly_labels],
        })
        return df


# ---------------------------------------------------------------------------
# Multi-Astronaut Dataset Generator
# ---------------------------------------------------------------------------

def generate_full_dataset(
    mission_duration_hours: int = 720,
    sample_rate_seconds: int = 30,
    anomaly_probability: float = 0.08,
    output_path: Optional[str] = None,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Generate a complete synthetic dataset for all astronauts.

    Parameters
    ----------
    mission_duration_hours : int
        Total simulated mission length in hours.
    sample_rate_seconds : int
        Biosignal sampling interval in seconds.
    anomaly_probability : float
        Probability of injecting an anomaly per time window.
    output_path : str or None
        If provided, saves the CSV to this path.
    verbose : bool
        Print progress messages.

    Returns
    -------
    pd.DataFrame
        Concatenated dataset for all astronauts.
    """
    frames: List[pd.DataFrame] = []
    astronauts = list(ASTRONAUT_PROFILES.keys())

    for i, ast_id in enumerate(astronauts):
        if verbose:
            print(f"  Simulating {ast_id} ({i+1}/{len(astronauts)})...")
        sim = AstronautSimulator(
            astronaut_id=ast_id,
            mission_duration_hours=mission_duration_hours,
            sample_rate_seconds=sample_rate_seconds,
            anomaly_probability=anomaly_probability,
            random_seed=42 + i * 7,
        )
        frames.append(sim.generate())

    df = pd.concat(frames, ignore_index=True)
    df = df.sort_values(["timestamp", "astronaut_id"]).reset_index(drop=True)

    if output_path:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        df.to_csv(output_path, index=False)
        if verbose:
            total_anomalies = df["is_anomaly"].sum()
            pct = 100 * total_anomalies / len(df)
            print(f"\n✓ Dataset saved → {output_path}")
            print(f"  Rows       : {len(df):,}")
            print(f"  Astronauts : {df['astronaut_id'].nunique()}")
            print(f"  Anomalies  : {total_anomalies:,} ({pct:.1f}%)")
            print(f"  Phases     : {df['mission_phase'].unique().tolist()}")

    return df


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse, sys
    parser = argparse.ArgumentParser(description="AstroHealth AI — Sensor Simulation")
    parser.add_argument("--hours",    type=int,   default=720,  help="Mission duration (hours)")
    parser.add_argument("--rate",     type=int,   default=30,   help="Sample rate (seconds)")
    parser.add_argument("--anomaly",  type=float, default=0.08, help="Anomaly probability")
    parser.add_argument("--output",   type=str,   default="data/synthetic_astronaut_data.csv")
    args = parser.parse_args()

    print("=" * 60)
    print("  AstroHealth AI — Synthetic Dataset Generator")
    print("=" * 60)
    generate_full_dataset(
        mission_duration_hours=args.hours,
        sample_rate_seconds=args.rate,
        anomaly_probability=args.anomaly,
        output_path=args.output,
        verbose=True,
    )
