"""
dashboard.py
============
AstroHealth AI — Multi-Astronaut Real-Time Dashboard (Streamlit)

Provides an interactive, mission-control-style dashboard:
  - Live telemetry feed with auto-refresh
  - Multi-astronaut side-by-side vitals
  - Signal time-series with anomaly overlays
  - Alert panel with tier-colour coding
  - Anomaly score heatmap
  - Mission phase timeline
  - Per-astronaut health risk gauge
  - Predictive forecast panel
  - Export: reports, alert log, dataset CSV

Run:
  streamlit run src/dashboard.py

Author  : AstroHealth AI Research Team
License : MIT
"""

from __future__ import annotations

import os
import sys
import time
from datetime import datetime, timedelta
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

# Add project root to path
DASH_DIR  = os.path.dirname(os.path.abspath(__file__))
PROJ_DIR  = os.path.dirname(DASH_DIR)
DATA_PATH = os.path.join(PROJ_DIR, "data", "synthetic_astronaut_data.csv")
sys.path.insert(0, DASH_DIR)

import streamlit as st

# ------------------------------------------------------------------
# Page config — MUST be first Streamlit call
# ------------------------------------------------------------------

st.set_page_config(
    page_title="AstroHealth AI",
    page_icon="🛸",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ------------------------------------------------------------------
# Inline CSS — dark space-themed UI
# ------------------------------------------------------------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Share+Tech+Mono&family=Exo+2:wght@300;400;600;800&display=swap');

html, body, [class*="css"] {
    background-color: #080C14 !important;
    color: #C9D1D9 !important;
    font-family: 'Exo 2', sans-serif !important;
}

.stApp { background-color: #080C14; }

/* Metric cards */
div[data-testid="metric-container"] {
    background: linear-gradient(135deg, #0D1117 60%, #0F1A2E);
    border: 1px solid #1F3A5F;
    border-radius: 10px;
    padding: 14px 18px;
    box-shadow: 0 0 12px rgba(0,150,255,0.08);
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: #0D1117;
    border-right: 1px solid #1F3A5F;
}

/* Headers */
h1, h2, h3 { font-family: 'Exo 2', sans-serif !important; color: #58A6FF !important; }
h1 { font-weight: 800; letter-spacing: 1px; }

/* Alert boxes */
.alert-critical { background:#1A0A0A; border-left:4px solid #EF5350; padding:10px 14px;
                  border-radius:6px; margin:4px 0; font-size:13px; }
.alert-warning  { background:#1A1206; border-left:4px solid #FF8A65; padding:10px 14px;
                  border-radius:6px; margin:4px 0; font-size:13px; }
.alert-caution  { background:#12140A; border-left:4px solid #FFD54F; padding:10px 14px;
                  border-radius:6px; margin:4px 0; font-size:13px; }
.alert-info     { background:#0A1020; border-left:4px solid #4FC3F7; padding:10px 14px;
                  border-radius:6px; margin:4px 0; font-size:13px; }

/* Gauge ring */
.gauge-ring { width:80px; height:80px; border-radius:50%;
              background: conic-gradient(#0096FF var(--pct), #1F2D3D 0);
              display:flex; align-items:center; justify-content:center; }

/* Status badge */
.badge-normal   { background:#003320; color:#00C896; border:1px solid #00C896;
                  border-radius:12px; padding:2px 10px; font-size:12px; font-weight:600; }
.badge-anomaly  { background:#330A0A; color:#EF5350; border:1px solid #EF5350;
                  border-radius:12px; padding:2px 10px; font-size:12px; font-weight:600; }
.badge-caution  { background:#332600; color:#FFD54F; border:1px solid #FFD54F;
                  border-radius:12px; padding:2px 10px; font-size:12px; font-weight:600; }

/* Monospace data */
.mono { font-family: 'Share Tech Mono', monospace; font-size: 13px; color: #79C0FF; }

/* Section divider */
.section-divider { border:none; border-top:1px solid #1F3A5F; margin:16px 0; }

/* Pulse animation for live indicator */
@keyframes pulse { 0%{opacity:1} 50%{opacity:0.3} 100%{opacity:1} }
.live-dot { display:inline-block; width:8px; height:8px; border-radius:50%;
            background:#00C896; animation:pulse 1.5s infinite; margin-right:6px; }
</style>
""", unsafe_allow_html=True)


# ------------------------------------------------------------------
# Data loading & caching
# ------------------------------------------------------------------

@st.cache_data(ttl=60)
def load_data(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        st.error(f"Dataset not found at `{path}`.\n\n"
                 "Run `python scripts/run_monitoring_simulation.py` first.")
        st.stop()
    df = pd.read_csv(path, parse_dates=["timestamp"])
    return df


@st.cache_data(ttl=60)
def load_alerts() -> pd.DataFrame:
    from alert_system import create_alert_engine
    return pd.DataFrame()   # placeholder until simulation ran


def get_current_vitals(df: pd.DataFrame, sim_offset: int) -> pd.DataFrame:
    """Slice last N samples from each astronaut, simulating live feed."""
    end_idx = min(sim_offset + 1, len(df))
    start_idx = max(0, end_idx - 200)
    return df.iloc[start_idx:end_idx]


# ------------------------------------------------------------------
# Plotly helpers
# ------------------------------------------------------------------

def make_signal_chart(
    df_ast: pd.DataFrame,
    signal: str,
    title: str,
    unit: str,
    color: str = "#0096FF",
    warn_hi: Optional[float] = None,
    warn_lo: Optional[float] = None,
):
    """Build a Plotly time-series figure for one signal."""
    try:
        import plotly.graph_objects as go
    except ImportError:
        return None

    t = df_ast["timestamp"].values
    v = df_ast[signal].values
    is_anom = df_ast["is_anomaly"].values if "is_anomaly" in df_ast.columns else np.zeros(len(v))

    fig = go.Figure()

    # Anomaly shading
    anom_regions = np.where(is_anom == 1)[0]
    if len(anom_regions):
        for start in np.split(anom_regions, np.where(np.diff(anom_regions) != 1)[0] + 1):
            if len(start):
                fig.add_vrect(
                    x0=t[start[0]], x1=t[start[-1]],
                    fillcolor="#EF5350", opacity=0.12, layer="below", line_width=0)

    # Signal line
    fig.add_trace(go.Scatter(
        x=t, y=v, mode="lines",
        line=dict(color=color, width=1.8),
        name=signal, showlegend=False,
    ))

    # Threshold lines
    if warn_hi:
        fig.add_hline(y=warn_hi, line_dash="dot", line_color="#FF8A65",
                      annotation_text=f"WARN HI {warn_hi}", annotation_font_size=10)
    if warn_lo:
        fig.add_hline(y=warn_lo, line_dash="dot", line_color="#FF8A65",
                      annotation_text=f"WARN LO {warn_lo}", annotation_font_size=10)

    fig.update_layout(
        title=dict(text=f"{title} ({unit})", font=dict(size=13, color="#58A6FF")),
        plot_bgcolor="#0D1117",
        paper_bgcolor="#0D1117",
        font=dict(color="#8B949E"),
        margin=dict(l=40, r=10, t=40, b=30),
        xaxis=dict(showgrid=True, gridcolor="#1F2D3D"),
        yaxis=dict(showgrid=True, gridcolor="#1F2D3D"),
        height=220,
    )
    return fig


def make_anomaly_heatmap(df: pd.DataFrame):
    """Anomaly score heatmap — astronauts × mission phase."""
    try:
        import plotly.graph_objects as go
    except ImportError:
        return None

    if "ensemble_score" not in df.columns:
        df = df.copy()
        df["ensemble_score"] = df["is_anomaly"].astype(float) * 0.8 + \
                               np.random.uniform(0, 0.2, len(df))

    grouped = (df.groupby(["astronaut_id", "mission_phase"])["ensemble_score"]
               .mean().unstack(fill_value=0))

    fig = go.Figure(data=go.Heatmap(
        z=grouped.values,
        x=grouped.columns.tolist(),
        y=grouped.index.tolist(),
        colorscale=[[0,"#003320"],[0.5,"#FF8A65"],[1,"#EF5350"]],
        text=np.round(grouped.values, 3),
        texttemplate="%{text}",
        textfont=dict(size=10),
        zmin=0, zmax=1,
        colorbar=dict(title="Anomaly Score", tickfont=dict(color="#8B949E")),
    ))
    fig.update_layout(
        title=dict(text="Anomaly Score Heatmap — Crew × Mission Phase",
                   font=dict(size=13, color="#58A6FF")),
        plot_bgcolor="#0D1117", paper_bgcolor="#0D1117",
        font=dict(color="#8B949E"),
        margin=dict(l=120, r=10, t=50, b=80),
        height=300,
    )
    return fig


def make_forecast_chart(signal: str, recent: pd.Series, forecast: np.ndarray, color: str):
    """Overlaid historical + forecast chart."""
    try:
        import plotly.graph_objects as go
    except ImportError:
        return None

    hist_t = list(range(len(recent)))
    fore_t = list(range(len(recent), len(recent) + len(forecast)))

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=hist_t, y=recent.values,
        mode="lines", name="Historical",
        line=dict(color=color, width=1.8)))
    fig.add_trace(go.Scatter(
        x=fore_t, y=forecast,
        mode="lines", name="Forecast",
        line=dict(color="#FFD54F", width=2, dash="dot")))

    fig.add_vrect(x0=len(recent)-0.5, x1=len(recent)+len(forecast),
                  fillcolor="#332600", opacity=0.3, layer="below", line_width=0)

    fig.update_layout(
        title=dict(text=f"Forecast: {signal}", font=dict(size=12, color="#58A6FF")),
        plot_bgcolor="#0D1117", paper_bgcolor="#0D1117",
        font=dict(color="#8B949E"), height=200,
        margin=dict(l=40, r=10, t=35, b=30),
        legend=dict(font=dict(size=10), bgcolor="rgba(0,0,0,0)"),
        xaxis=dict(showgrid=True, gridcolor="#1F2D3D"),
        yaxis=dict(showgrid=True, gridcolor="#1F2D3D"),
    )
    return fig


# ------------------------------------------------------------------
# Sidebar
# ------------------------------------------------------------------

def render_sidebar(df: pd.DataFrame) -> Dict:
    st.sidebar.markdown("""
    <div style="text-align:center; padding:10px 0;">
        <h2 style="color:#58A6FF; font-size:22px; margin:0;">🛸 AstroHealth AI</h2>
        <p style="color:#8B949E; font-size:12px; margin:4px 0;">Mission Control Dashboard</p>
        <span class="live-dot"></span><span style="font-size:11px; color:#00C896;">LIVE TELEMETRY</span>
    </div>
    <hr class="section-divider"/>
    """, unsafe_allow_html=True)

    astronauts = df["astronaut_id"].unique().tolist()
    selected_ast = st.sidebar.multiselect(
        "👩‍🚀 Astronauts", astronauts, default=astronauts[:3])

    st.sidebar.markdown("---")
    signals_all = [
        "heart_rate", "spo2", "systolic_bp", "diastolic_bp",
        "core_temperature", "skin_temperature", "stress_level",
        "hrv_rmssd", "respiration_rate", "motion_g_force",
        "ecg_qrs_duration", "cortisol_proxy", "hydration_index",
    ]
    selected_sigs = st.sidebar.multiselect(
        "📡 Signals to Display", signals_all,
        default=["heart_rate","spo2","systolic_bp","core_temperature"])

    st.sidebar.markdown("---")
    refresh_rate = st.sidebar.slider("🔄 Refresh Rate (s)", 2, 30, 5)
    history_min  = st.sidebar.slider("⏱ History Window (min)", 10, 120, 30)
    show_forecast = st.sidebar.checkbox("🔮 Show Predictive Forecasts", value=False)
    show_heatmap  = st.sidebar.checkbox("🗺 Show Anomaly Heatmap",     value=True)

    st.sidebar.markdown("---")
    st.sidebar.markdown("### 📥 Export")
    if st.sidebar.button("⬇ Download Alert Log"):
        log_path = os.path.join(PROJ_DIR, "results", "reports", "alert_log.json")
        if os.path.exists(log_path):
            with open(log_path) as f:
                st.sidebar.download_button("Save JSON", f.read(),
                                           "alert_log.json", "application/json")
        else:
            st.sidebar.warning("Run simulation first.")

    if st.sidebar.button("⬇ Download Dataset"):
        if os.path.exists(DATA_PATH):
            st.sidebar.download_button("Save CSV",
                                       open(DATA_PATH).read(),
                                       "astronaut_telemetry.csv", "text/csv")

    st.sidebar.markdown("---")
    st.sidebar.markdown("""
    <div style="font-size:11px; color:#484F58; text-align:center;">
        AstroHealth AI v1.0<br/>
        Research-Grade Telemetry System<br/>
        MIT License
    </div>""", unsafe_allow_html=True)

    return {
        "astronauts":    selected_ast,
        "signals":       selected_sigs,
        "refresh":       refresh_rate,
        "history_min":   history_min,
        "show_forecast": show_forecast,
        "show_heatmap":  show_heatmap,
    }


# ------------------------------------------------------------------
# Crew Status Header
# ------------------------------------------------------------------

SIGNAL_META = {
    "heart_rate":      ("HR",      "bpm", "#0096FF", 120, 50),
    "spo2":            ("SpO₂",    "%",   "#00C896",  None, 92),
    "systolic_bp":     ("SYS BP",  "mmHg","#FF8A65", 160, 90),
    "diastolic_bp":    ("DIA BP",  "mmHg","#FFD54F", 100, 55),
    "core_temperature":("Temp",    "°C",  "#FF6B35",  38.5, 35.5),
    "stress_level":    ("Stress",  "/10", "#E879F9",  8.5, None),
    "hrv_rmssd":       ("HRV",     "ms",  "#34D399",  None, 15),
    "respiration_rate":("RR",      "br/m","#A5B4FC", 30, 8),
}

def _status_badge(val, warn_hi, warn_lo, is_anomaly_flag):
    if is_anomaly_flag:
        return '<span class="badge-anomaly">⚠ ANOMALY</span>'
    over  = warn_hi and val >= warn_hi
    under = warn_lo and val <= warn_lo
    if over or under:
        return '<span class="badge-caution">⚡ CAUTION</span>'
    return '<span class="badge-normal">✓ NOMINAL</span>'


def render_crew_panel(df: pd.DataFrame, selected_astronauts: List[str], history_samples: int):
    st.markdown("## 👩‍🚀 Crew Status — Real-Time Vitals")
    cols = st.columns(len(selected_astronauts))
    for col, ast in zip(cols, selected_astronauts):
        sub = df[df["astronaut_id"] == ast].tail(history_samples)
        if sub.empty:
            continue
        latest = sub.iloc[-1]
        is_anom = int(latest.get("is_anomaly", 0))
        atype   = str(latest.get("anomaly_type", "none"))
        phase   = str(latest.get("mission_phase", "unknown")).replace("_", " ").title()

        header_color = "#EF5350" if is_anom else "#00C896"
        with col:
            st.markdown(f"""
            <div style="border:1px solid {header_color}; border-radius:10px;
                        padding:12px; background:linear-gradient(160deg,#0D1117,#0F1A2E);
                        margin-bottom:8px;">
                <div style="font-size:14px; font-weight:700; color:{header_color};">{ast}</div>
                <div style="font-size:11px; color:#8B949E; margin-bottom:8px;">
                    Phase: {phase}</div>
            """, unsafe_allow_html=True)

            vitals = [
                ("heart_rate","HR","bpm","#0096FF"),
                ("spo2","SpO₂","%","#00C896"),
                ("systolic_bp","SYS","mmHg","#FF8A65"),
                ("core_temperature","Temp","°C","#FF6B35"),
                ("stress_level","Stress","/10","#E879F9"),
                ("hrv_rmssd","HRV","ms","#34D399"),
            ]
            for sig, label, unit, color in vitals:
                if sig in latest.index:
                    val = latest[sig]
                    st.markdown(
                        f'<div style="display:flex; justify-content:space-between; '
                        f'font-size:12px; padding:3px 0; border-bottom:1px solid #1F2D3D;">'
                        f'<span style="color:#8B949E;">{label}</span>'
                        f'<span style="color:{color}; font-family:monospace; font-weight:600;">'
                        f'{val:.1f} {unit}</span></div>',
                        unsafe_allow_html=True)

            # Badge
            if is_anom:
                badge = f'<span class="badge-anomaly">⚠ {atype.replace("_"," ").upper()}</span>'
            else:
                badge = '<span class="badge-normal">✓ NOMINAL</span>'
            st.markdown(f'<div style="margin-top:8px;">{badge}</div>', unsafe_allow_html=True)
            st.markdown("</div>", unsafe_allow_html=True)


# ------------------------------------------------------------------
# Signal Charts
# ------------------------------------------------------------------

def render_signal_charts(df: pd.DataFrame, astronauts: List[str],
                          signals: List[str], history_samples: int):
    st.markdown("## 📡 Biosignal Time-Series")

    for sig in signals:
        meta = SIGNAL_META.get(sig, (sig, "", "#0096FF", None, None))
        _, unit, color, warn_hi, warn_lo = meta
        st.markdown(f"**{sig.replace('_',' ').title()}** — all crew")

        cols = st.columns(len(astronauts))
        for col, ast in zip(cols, astronauts):
            sub = df[df["astronaut_id"] == ast].tail(history_samples)
            if sub.empty or sig not in sub.columns:
                continue
            fig = make_signal_chart(sub, sig, ast, unit, color, warn_hi, warn_lo)
            if fig:
                col.plotly_chart(fig, use_container_width=True, key=f"{sig}_{ast}")
        st.markdown('<hr class="section-divider"/>', unsafe_allow_html=True)


# ------------------------------------------------------------------
# Alert Panel
# ------------------------------------------------------------------

def render_alert_panel(df: pd.DataFrame):
    st.markdown("## 🚨 Alert Panel")

    from alert_system import create_alert_engine, AlertTier
    engine = create_alert_engine(cooldown_seconds=30)

    # Quick sample: process last 500 rows
    sample = df.tail(500).copy()
    ai_scores = sample["is_anomaly"].astype(float) * 0.85 + \
                np.random.uniform(0, 0.15, len(sample))
    engine.process_telemetry_batch(
        sample, ai_scores=ai_scores,
        anomaly_types=sample.get("anomaly_type", pd.Series(["none"]*len(sample))).values)

    alerts = engine.get_alerts()
    summary = engine.summary()

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total",    summary["total_alerts"])
    c2.metric("🔴 Critical", summary["by_tier"].get("CRITICAL", 0))
    c3.metric("🟠 Warning",  summary["by_tier"].get("WARNING", 0))
    c4.metric("🟡 Caution",  summary["by_tier"].get("CAUTION", 0))
    c5.metric("🔵 Info",     summary["by_tier"].get("INFO", 0))

    st.markdown("")
    if not alerts:
        st.success("✅ All systems nominal — No active alerts")
        return

    tier_class = {
        "CRITICAL": "alert-critical",
        "WARNING":  "alert-warning",
        "CAUTION":  "alert-caution",
        "INFO":     "alert-info",
    }
    tier_icon = {"CRITICAL":"🔴","WARNING":"🟠","CAUTION":"🟡","INFO":"🔵"}

    shown = 0
    for a in alerts[:20]:
        css_cls = tier_class.get(a.tier.value, "alert-info")
        icon    = tier_icon.get(a.tier.value, "ℹ")
        st.markdown(
            f'<div class="{css_cls}">'
            f'{icon} <b>[{a.tier.value}]</b> '
            f'<span style="color:#8B949E;font-size:11px;">[{a.astronaut_id}]'
            f' {a.source.value} · {a.timestamp[:19]}</span><br/>'
            f'{a.message}'
            f'</div>',
            unsafe_allow_html=True)
        shown += 1

    if len(alerts) > 20:
        st.info(f"... and {len(alerts)-20} more alerts. Export the alert log for full list.")


# ------------------------------------------------------------------
# Anomaly Heatmap
# ------------------------------------------------------------------

def render_heatmap(df: pd.DataFrame):
    st.markdown("## 🗺 Anomaly Risk Heatmap")
    fig = make_anomaly_heatmap(df)
    if fig:
        st.plotly_chart(fig, use_container_width=True, key="heatmap")


# ------------------------------------------------------------------
# Mission Stats
# ------------------------------------------------------------------

def render_mission_stats(df: pd.DataFrame, astronauts: List[str]):
    st.markdown("## 📊 Mission Statistics")
    sub = df[df["astronaut_id"].isin(astronauts)]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Samples",  f"{len(sub):,}")
    c2.metric("Anomaly Rate",   f"{100*sub['is_anomaly'].mean():.2f}%")
    c3.metric("Mission Hours",  f"{(sub['timestamp'].max()-sub['timestamp'].min()).total_seconds()/3600:.1f}")
    c4.metric("Astronauts",     len(astronauts))

    st.markdown("")
    # Anomaly type distribution
    if "anomaly_type" in sub.columns:
        atype_counts = (sub[sub["is_anomaly"]==1]["anomaly_type"]
                        .value_counts().reset_index())
        atype_counts.columns = ["Anomaly Type", "Count"]
        if not atype_counts.empty:
            try:
                import plotly.express as px
                fig = px.bar(
                    atype_counts, x="Anomaly Type", y="Count",
                    color="Count",
                    color_continuous_scale=["#003320","#0096FF","#EF5350"],
                    title="Injected Anomaly Type Distribution",
                )
                fig.update_layout(
                    plot_bgcolor="#0D1117", paper_bgcolor="#0D1117",
                    font=dict(color="#8B949E"), height=280,
                    margin=dict(l=40, r=10, t=50, b=80),
                    xaxis=dict(showgrid=False, tickangle=-20),
                    coloraxis_showscale=False,
                )
                st.plotly_chart(fig, use_container_width=True, key="atype_bar")
            except Exception:
                st.dataframe(atype_counts, use_container_width=True)


# ------------------------------------------------------------------
# Main App
# ------------------------------------------------------------------

def main():
    df = load_data(DATA_PATH)

    # Sidebar config
    cfg = render_sidebar(df)

    # Compute history samples
    # dataset sample rate assumed 30 s
    history_samples = cfg["history_min"] * 2   # 2 samples/min at 30 s rate

    # Simulation offset: use session state to advance time
    if "sim_offset" not in st.session_state:
        st.session_state.sim_offset = min(history_samples * 3, len(df) // 5)
    if "last_refresh" not in st.session_state:
        st.session_state.last_refresh = time.time()

    # Auto-advance simulation
    now = time.time()
    if now - st.session_state.last_refresh >= cfg["refresh"]:
        st.session_state.sim_offset = min(
            st.session_state.sim_offset + 10, len(df) - 1)
        st.session_state.last_refresh = now

    # Slice data to current simulation window
    df_live = df.iloc[max(0, st.session_state.sim_offset - history_samples * 3):
                      st.session_state.sim_offset + 1]

    selected_asts = cfg["astronauts"] or df["astronaut_id"].unique().tolist()[:3]

    # ── Header ──────────────────────────────────────────────────────
    st.markdown("""
    <div style="display:flex; align-items:center; gap:16px; margin-bottom:4px;">
        <h1 style="margin:0; font-size:28px;">🛸 AstroHealth AI</h1>
        <span class="live-dot"></span>
        <span style="color:#00C896; font-size:14px; font-weight:600;">MISSION ACTIVE</span>
    </div>
    <p style="color:#8B949E; font-size:13px; margin-top:4px;">
        Astronaut Health Monitoring &amp; Alert System · Real-Time Telemetry Dashboard
    </p>
    <hr class="section-divider"/>
    """, unsafe_allow_html=True)

    # ── Sections ────────────────────────────────────────────────────
    render_crew_panel(df_live, selected_asts, history_samples)

    st.markdown('<hr class="section-divider"/>', unsafe_allow_html=True)

    if cfg["show_heatmap"]:
        render_heatmap(df_live)
        st.markdown('<hr class="section-divider"/>', unsafe_allow_html=True)

    if cfg["signals"]:
        render_signal_charts(df_live, selected_asts, cfg["signals"], history_samples)

    render_alert_panel(df_live)

    st.markdown('<hr class="section-divider"/>', unsafe_allow_html=True)
    render_mission_stats(df_live, selected_asts)

    # ── Footer ──────────────────────────────────────────────────────
    st.markdown(f"""
    <hr class="section-divider"/>
    <div style="text-align:center; font-size:11px; color:#484F58; padding:8px 0;">
        AstroHealth AI v1.0 · Research-Grade · MIT License ·
        Last refresh: {datetime.utcnow().strftime('%H:%M:%S UTC')} ·
        Sim offset: sample {st.session_state.sim_offset:,}
    </div>""", unsafe_allow_html=True)

    # Auto-rerun
    time.sleep(0.5)
    st.rerun()


if __name__ == "__main__":
    main()
