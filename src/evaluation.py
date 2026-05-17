"""
evaluation.py
=============
AstroHealth AI — Evaluation & Reporting Module

Comprehensive evaluation framework covering:
  - Anomaly detection metrics (precision, recall, F1, ROC-AUC, PR-AUC)
  - Predictive model metrics (RMSE, MAE, R² per signal)
  - Per-astronaut breakdown
  - Per-anomaly-type breakdown
  - Publication-quality visualisation (confusion matrix, ROC, PR curves,
    signal reconstruction comparison, residual distribution)
  - JSON + Markdown report generation

Author  : AstroHealth AI Research Team
License : MIT
"""

from __future__ import annotations

import json
import os
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, average_precision_score,
    classification_report, confusion_matrix,
    f1_score, precision_score, recall_score,
    roc_auc_score, roc_curve, precision_recall_curve,
    mean_absolute_error, mean_squared_error, r2_score,
)

# Optional: seaborn for heatmaps
try:
    import seaborn as sns
    SNS_AVAILABLE = True
except ImportError:
    SNS_AVAILABLE = False


# ---------------------------------------------------------------------------
# Colour palette
# ---------------------------------------------------------------------------

PALETTE = {
    "primary":    "#0096FF",
    "secondary":  "#FF6B35",
    "success":    "#00C896",
    "danger":     "#EF5350",
    "warning":    "#FFD54F",
    "bg":         "#0D1117",
    "grid":       "#21262D",
}

plt.rcParams.update({
    "figure.facecolor": PALETTE["bg"],
    "axes.facecolor":   PALETTE["bg"],
    "axes.edgecolor":   "#484F58",
    "axes.labelcolor":  "#C9D1D9",
    "xtick.color":      "#8B949E",
    "ytick.color":      "#8B949E",
    "text.color":       "#C9D1D9",
    "grid.color":       PALETTE["grid"],
    "grid.linestyle":   "--",
    "grid.alpha":       0.5,
    "font.family":      "DejaVu Sans",
})


# ---------------------------------------------------------------------------
# Anomaly Detection Evaluation
# ---------------------------------------------------------------------------

class AnomalyEvaluator:
    """
    Evaluates binary anomaly detection performance.

    Parameters
    ----------
    y_true    : ground-truth labels (0/1)
    y_pred    : predicted labels (0/1)
    y_scores  : continuous anomaly scores [0, 1]
    metadata  : optional DataFrame with astronaut_id, anomaly_type columns
    """

    def __init__(
        self,
        y_true:   np.ndarray,
        y_pred:   np.ndarray,
        y_scores: np.ndarray,
        metadata: Optional[pd.DataFrame] = None,
    ):
        self.y_true   = np.asarray(y_true,   dtype=int)
        self.y_pred   = np.asarray(y_pred,   dtype=int)
        self.y_scores = np.asarray(y_scores, dtype=float)
        self.metadata = metadata

    # ------------------------------------------------------------------
    def compute_metrics(self) -> Dict:
        yt, yp, ys = self.y_true, self.y_pred, self.y_scores
        report = classification_report(
            yt, yp, target_names=["Normal", "Anomaly"],
            output_dict=True, zero_division=0)

        metrics = {
            "accuracy":              float(accuracy_score(yt, yp)),
            "precision":             float(precision_score(yt, yp, zero_division=0)),
            "recall":                float(recall_score(yt, yp, zero_division=0)),
            "f1":                    float(f1_score(yt, yp, zero_division=0)),
            "roc_auc":               float(roc_auc_score(yt, ys)),
            "avg_precision":         float(average_precision_score(yt, ys)),
            "confusion_matrix":      confusion_matrix(yt, yp).tolist(),
            "classification_report": report,
            "n_total":               int(len(yt)),
            "n_anomaly_true":        int(yt.sum()),
            "n_anomaly_pred":        int(yp.sum()),
        }
        return metrics

    # ------------------------------------------------------------------
    def per_astronaut_metrics(self) -> Optional[pd.DataFrame]:
        if self.metadata is None or "astronaut_id" not in self.metadata.columns:
            return None
        rows = []
        for ast in self.metadata["astronaut_id"].unique():
            mask = self.metadata["astronaut_id"] == ast
            yt = self.y_true[mask]
            yp = self.y_pred[mask]
            ys = self.y_scores[mask]
            if yt.sum() == 0:
                roc = float("nan")
            else:
                roc = float(roc_auc_score(yt, ys))
            rows.append({
                "astronaut_id": ast,
                "n_samples":    len(yt),
                "n_anomalies":  int(yt.sum()),
                "precision":    float(precision_score(yt, yp, zero_division=0)),
                "recall":       float(recall_score(yt, yp, zero_division=0)),
                "f1":           float(f1_score(yt, yp, zero_division=0)),
                "roc_auc":      roc,
            })
        return pd.DataFrame(rows).set_index("astronaut_id")

    # ------------------------------------------------------------------
    def per_anomaly_type_metrics(self) -> Optional[pd.DataFrame]:
        if self.metadata is None or "anomaly_type" not in self.metadata.columns:
            return None
        rows = []
        for atype in self.metadata["anomaly_type"].unique():
            if atype == "none":
                continue
            mask = (self.metadata["anomaly_type"] == atype)
            normal_mask = (self.metadata["anomaly_type"] == "none")
            combined = mask | normal_mask
            yt = self.y_true[combined]
            yp = self.y_pred[combined]
            ys = self.y_scores[combined]
            rows.append({
                "anomaly_type": atype,
                "n_samples":    int(mask.sum()),
                "recall":       float(recall_score(yt, yp, zero_division=0)),
                "f1":           float(f1_score(yt, yp, zero_division=0)),
            })
        return pd.DataFrame(rows).set_index("anomaly_type")

    # ------------------------------------------------------------------
    def plot_all(self, save_dir: str) -> List[str]:
        """Generate all evaluation plots. Returns list of saved file paths."""
        os.makedirs(save_dir, exist_ok=True)
        paths = []
        paths.append(self._plot_roc_pr(save_dir))
        paths.append(self._plot_confusion_matrix(save_dir))
        paths.append(self._plot_score_distribution(save_dir))
        if self.metadata is not None:
            paths.append(self._plot_per_astronaut(save_dir))
        return [p for p in paths if p]

    def _plot_roc_pr(self, save_dir: str) -> str:
        fig, axes = plt.subplots(1, 2, figsize=(13, 5))
        fig.patch.set_facecolor(PALETTE["bg"])

        # ROC
        fpr, tpr, _ = roc_curve(self.y_true, self.y_scores)
        auc = roc_auc_score(self.y_true, self.y_scores)
        axes[0].plot(fpr, tpr, color=PALETTE["primary"], lw=2.5,
                     label=f"AUC = {auc:.4f}")
        axes[0].plot([0,1],[0,1], "--", color="#484F58", lw=1)
        axes[0].fill_between(fpr, tpr, alpha=0.15, color=PALETTE["primary"])
        axes[0].set_title("ROC Curve — Anomaly Detection", fontsize=13, pad=12)
        axes[0].set_xlabel("False Positive Rate"); axes[0].set_ylabel("True Positive Rate")
        axes[0].legend(fontsize=11); axes[0].grid(True)

        # PR
        prec, rec, _ = precision_recall_curve(self.y_true, self.y_scores)
        ap = average_precision_score(self.y_true, self.y_scores)
        axes[1].plot(rec, prec, color=PALETTE["secondary"], lw=2.5,
                     label=f"AP = {ap:.4f}")
        axes[1].fill_between(rec, prec, alpha=0.15, color=PALETTE["secondary"])
        axes[1].set_title("Precision-Recall Curve", fontsize=13, pad=12)
        axes[1].set_xlabel("Recall"); axes[1].set_ylabel("Precision")
        axes[1].legend(fontsize=11); axes[1].grid(True)

        plt.suptitle("AstroHealth AI — Anomaly Detector Performance", fontsize=14, y=1.01)
        plt.tight_layout()
        path = os.path.join(save_dir, "roc_pr_curves.png")
        plt.savefig(path, dpi=150, bbox_inches="tight", facecolor=PALETTE["bg"])
        plt.close()
        return path

    def _plot_confusion_matrix(self, save_dir: str) -> str:
        cm = confusion_matrix(self.y_true, self.y_pred)
        fig, ax = plt.subplots(figsize=(6, 5))
        fig.patch.set_facecolor(PALETTE["bg"])
        if SNS_AVAILABLE:
            sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                        xticklabels=["Normal","Anomaly"],
                        yticklabels=["Normal","Anomaly"],
                        ax=ax, cbar=True)
        else:
            im = ax.imshow(cm, cmap="Blues")
            for i in range(2):
                for j in range(2):
                    ax.text(j, i, cm[i,j], ha="center", va="center",
                            fontsize=18, fontweight="bold",
                            color="white" if cm[i,j] > cm.max()/2 else "black")
            ax.set_xticks([0,1]); ax.set_yticks([0,1])
            ax.set_xticklabels(["Normal","Anomaly"])
            ax.set_yticklabels(["Normal","Anomaly"])
            plt.colorbar(im, ax=ax)
        ax.set_xlabel("Predicted", fontsize=12)
        ax.set_ylabel("Actual", fontsize=12)
        ax.set_title("Confusion Matrix", fontsize=13, pad=10)
        plt.tight_layout()
        path = os.path.join(save_dir, "confusion_matrix.png")
        plt.savefig(path, dpi=150, bbox_inches="tight", facecolor=PALETTE["bg"])
        plt.close()
        return path

    def _plot_score_distribution(self, save_dir: str) -> str:
        fig, ax = plt.subplots(figsize=(10, 4))
        fig.patch.set_facecolor(PALETTE["bg"])
        scores_normal  = self.y_scores[self.y_true == 0]
        scores_anomaly = self.y_scores[self.y_true == 1]
        bins = np.linspace(0, 1, 50)
        ax.hist(scores_normal,  bins=bins, alpha=0.7, color=PALETTE["success"],
                label="Normal", density=True)
        ax.hist(scores_anomaly, bins=bins, alpha=0.7, color=PALETTE["danger"],
                label="Anomaly", density=True)
        ax.set_xlabel("Ensemble Anomaly Score", fontsize=12)
        ax.set_ylabel("Density", fontsize=12)
        ax.set_title("Anomaly Score Distribution by Class", fontsize=13, pad=10)
        ax.legend(fontsize=11); ax.grid(True)
        plt.tight_layout()
        path = os.path.join(save_dir, "score_distribution.png")
        plt.savefig(path, dpi=150, bbox_inches="tight", facecolor=PALETTE["bg"])
        plt.close()
        return path

    def _plot_per_astronaut(self, save_dir: str) -> Optional[str]:
        df = self.per_astronaut_metrics()
        if df is None or df.empty:
            return None
        metrics_to_plot = ["precision", "recall", "f1", "roc_auc"]
        x = np.arange(len(df))
        width = 0.2
        fig, ax = plt.subplots(figsize=(12, 5))
        fig.patch.set_facecolor(PALETTE["bg"])
        colors = [PALETTE["primary"], PALETTE["secondary"],
                  PALETTE["success"], PALETTE["warning"]]
        for i, (metric, color) in enumerate(zip(metrics_to_plot, colors)):
            vals = df[metric].fillna(0).values
            ax.bar(x + i*width, vals, width, label=metric.upper(), color=color, alpha=0.85)
        ax.set_xticks(x + width * 1.5)
        ax.set_xticklabels(df.index, fontsize=10, rotation=15)
        ax.set_ylim(0, 1.1)
        ax.set_ylabel("Score", fontsize=12)
        ax.set_title("Anomaly Detection Performance — Per Astronaut", fontsize=13, pad=10)
        ax.legend(fontsize=10); ax.grid(True, axis="y")
        plt.tight_layout()
        path = os.path.join(save_dir, "per_astronaut_metrics.png")
        plt.savefig(path, dpi=150, bbox_inches="tight", facecolor=PALETTE["bg"])
        plt.close()
        return path


# ---------------------------------------------------------------------------
# Predictive Model Evaluation
# ---------------------------------------------------------------------------

class PredictiveEvaluator:
    """Evaluates LSTM forecaster per-signal regression metrics."""

    def __init__(self, metrics_dict: Dict[str, Dict]):
        """
        Parameters
        ----------
        metrics_dict : output of AstroHealthPredictor.evaluate()
          { signal_name: {"RMSE": float, "MAE": float, "R2": float} }
        """
        self.metrics = metrics_dict

    def to_dataframe(self) -> pd.DataFrame:
        rows = []
        for sig, m in self.metrics.items():
            rows.append({"Signal": sig, **m})
        return pd.DataFrame(rows).set_index("Signal")

    def plot_metrics(self, save_dir: str) -> str:
        os.makedirs(save_dir, exist_ok=True)
        df = self.to_dataframe()
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        fig.patch.set_facecolor(PALETTE["bg"])
        colors = [PALETTE["primary"], PALETTE["secondary"], PALETTE["success"]]

        for ax, col, color in zip(axes, ["RMSE", "MAE", "R2"], colors):
            vals = df[col].values
            bars = ax.barh(df.index, vals, color=color, alpha=0.85, edgecolor="none")
            ax.set_xlabel(col, fontsize=12)
            ax.set_title(f"Predictor {col} by Signal", fontsize=12, pad=8)
            ax.grid(True, axis="x")
            for bar, val in zip(bars, vals):
                ax.text(bar.get_width() + 0.005 * vals.max(),
                        bar.get_y() + bar.get_height() / 2,
                        f"{val:.3f}", va="center", fontsize=9)

        plt.suptitle("AstroHealth AI — Predictive Model Evaluation", fontsize=14, y=1.02)
        plt.tight_layout()
        path = os.path.join(save_dir, "predictive_metrics.png")
        plt.savefig(path, dpi=150, bbox_inches="tight", facecolor=PALETTE["bg"])
        plt.close()
        return path


# ---------------------------------------------------------------------------
# Biosignal Time-Series Visualisation
# ---------------------------------------------------------------------------

def plot_biosignal_overview(
    df: pd.DataFrame,
    astronaut_id: str,
    signals: Optional[List[str]] = None,
    save_dir: Optional[str] = None,
    max_samples: int = 2000,
) -> str:
    """
    Multi-panel time-series overview with anomaly shading for one astronaut.
    """
    signals = signals or [
        "heart_rate", "spo2", "systolic_bp",
        "core_temperature", "stress_level", "hrv_rmssd",
    ]
    sub = df[df["astronaut_id"] == astronaut_id].iloc[:max_samples].copy()
    if sub.empty:
        return ""

    n = len(signals)
    fig = plt.figure(figsize=(16, n * 2.5))
    gs  = gridspec.GridSpec(n, 1, hspace=0.05)
    fig.patch.set_facecolor(PALETTE["bg"])

    anomaly_mask = sub["is_anomaly"].values.astype(bool)
    t = np.arange(len(sub))

    SIGNAL_UNITS = {
        "heart_rate": "bpm", "spo2": "%", "systolic_bp": "mmHg",
        "core_temperature": "°C", "stress_level": "score",
        "hrv_rmssd": "ms", "respiration_rate": "br/min",
        "diastolic_bp": "mmHg",
    }

    for i, sig in enumerate(signals):
        ax = fig.add_subplot(gs[i])
        if sig not in sub.columns:
            continue
        vals = sub[sig].values

        ax.plot(t, vals, color=PALETTE["primary"], lw=1.2, alpha=0.9)
        # Shade anomalous regions
        ax.fill_between(t, vals.min(), vals.max(),
                        where=anomaly_mask,
                        color=PALETTE["danger"], alpha=0.25, label="Anomaly" if i==0 else "")
        unit = SIGNAL_UNITS.get(sig, "")
        ax.set_ylabel(f"{sig}\n({unit})", fontsize=9, labelpad=4)
        ax.grid(True, alpha=0.4)
        if i < n - 1:
            ax.set_xticklabels([])
        ax.set_xlim(0, len(t))
        # Annotate anomaly type changes
        if i == 0:
            prev = "none"
            for j, atype in enumerate(sub["anomaly_type"].values):
                if atype != "none" and atype != prev:
                    ax.axvline(j, color=PALETTE["warning"], lw=1, alpha=0.6)
                    ax.text(j, vals.max(), atype.replace("_"," ")[:10],
                            fontsize=6, color=PALETTE["warning"],
                            rotation=90, va="top")
                prev = atype
            ax.legend(fontsize=9, loc="upper right")

    axes_list = fig.get_axes()
    axes_list[-1].set_xlabel("Sample Index (30s intervals)", fontsize=11)
    fig.suptitle(f"AstroHealth AI — Biosignal Overview: {astronaut_id}",
                 fontsize=14, y=1.01, color="#E6EDF3")

    plt.tight_layout()
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        path = os.path.join(save_dir, f"biosignal_overview_{astronaut_id}.png")
        plt.savefig(path, dpi=150, bbox_inches="tight", facecolor=PALETTE["bg"])
        plt.close()
        return path
    plt.show()
    return ""


# ---------------------------------------------------------------------------
# Report generator
# ---------------------------------------------------------------------------

def generate_report(
    anomaly_metrics: Dict,
    predictive_metrics: Dict,
    alert_summary: Dict,
    save_dir: str,
) -> Tuple[str, str]:
    """
    Generate a JSON + Markdown evaluation report.

    Returns
    -------
    json_path : str
    md_path   : str
    """
    os.makedirs(save_dir, exist_ok=True)
    timestamp = datetime.utcnow().isoformat()

    # JSON
    report = {
        "generated_at":      timestamp,
        "anomaly_detection": anomaly_metrics,
        "predictive_model":  predictive_metrics,
        "alert_summary":     alert_summary,
    }
    json_path = os.path.join(save_dir, "evaluation_report.json")
    with open(json_path, "w") as f:
        json.dump(report, f, indent=2)

    # Markdown
    md_lines = [
        "# AstroHealth AI — Evaluation Report",
        f"\n**Generated:** `{timestamp}`\n",
        "---",
        "## 1. Anomaly Detection Performance",
        "",
        f"| Metric | Value |",
        f"|--------|-------|",
        f"| Accuracy       | {anomaly_metrics.get('accuracy',0):.4f} |",
        f"| Precision      | {anomaly_metrics.get('precision',0):.4f} |",
        f"| Recall         | {anomaly_metrics.get('recall',0):.4f} |",
        f"| F1 Score       | {anomaly_metrics.get('f1',0):.4f} |",
        f"| ROC-AUC        | {anomaly_metrics.get('roc_auc',0):.4f} |",
        f"| Avg Precision  | {anomaly_metrics.get('avg_precision',0):.4f} |",
        f"| True Anomalies | {anomaly_metrics.get('n_anomaly_true',0)} |",
        f"| Pred Anomalies | {anomaly_metrics.get('n_anomaly_pred',0)} |",
        "",
        "---",
        "## 2. Predictive Model Performance (LSTM)",
        "",
        "| Signal | RMSE | MAE | R² |",
        "|--------|------|-----|-----|",
    ]
    for sig, m in predictive_metrics.items():
        md_lines.append(
            f"| {sig} | {m.get('RMSE',0):.4f} | {m.get('MAE',0):.4f} | {m.get('R2',0):.4f} |"
        )

    md_lines += [
        "",
        "---",
        "## 3. Alert System Summary",
        "",
        f"- **Total Alerts:** {alert_summary.get('total_alerts', 0)}",
        f"- **Unacknowledged:** {alert_summary.get('unacknowledged', 0)}",
        f"- **By Tier:** {json.dumps(alert_summary.get('by_tier', {}))}",
        f"- **By Source:** {json.dumps(alert_summary.get('by_source', {}))}",
        "",
        "---",
        "## 4. Plots",
        "",
        "| Plot | File |",
        "|------|------|",
        "| ROC & PR Curves | `roc_pr_curves.png` |",
        "| Confusion Matrix | `confusion_matrix.png` |",
        "| Score Distribution | `score_distribution.png` |",
        "| Per-Astronaut Metrics | `per_astronaut_metrics.png` |",
        "| Predictive Metrics | `predictive_metrics.png` |",
        "| Biosignal Overviews | `biosignal_overview_*.png` |",
        "",
        "---",
        "*AstroHealth AI — Research-Grade Astronaut Health Monitoring System*",
    ]

    md_path = os.path.join(save_dir, "evaluation_report.md")
    with open(md_path, "w") as f:
        f.write("\n".join(md_lines))

    print(f"  [Evaluation] Report saved → {json_path}")
    print(f"  [Evaluation] Report saved → {md_path}")
    return json_path, md_path
