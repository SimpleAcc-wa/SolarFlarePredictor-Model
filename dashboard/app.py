from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import torch
from torch import nn
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.dataset import XrayWindowDataset
from src.features import build_features, summarize_risk
from src.inference import predict_with_model
from src.model import SolarFlareTemporalModel
from src.preprocessing import load_uploaded_files


st.set_page_config(page_title="SuryaRakshak", page_icon="S", layout="wide")


def inject_css() -> None:
    st.markdown(
        """
        <style>
        :root {
          --bg: #030913;
          --panel: #06111f;
          --panel2: #081827;
          --line: #203a54;
          --line2: #2b526f;
          --text: #edf6ff;
          --muted: #9fb1c5;
          --orange: #ff9d1b;
          --yellow: #ffd33d;
          --cyan: #24d7ee;
          --purple: #bc61ff;
          --red: #ff5757;
          --green: #3dd66d;
        }
        .stApp {
          background:
            radial-gradient(circle at 94% 3%, rgba(255, 122, 31, .22), transparent 19rem),
            radial-gradient(circle at 35% 105%, rgba(36, 215, 238, .09), transparent 24rem),
            var(--bg);
          color: var(--text);
        }
        #MainMenu, footer, header { visibility: hidden; }
        .block-container { padding: 1rem 1.1rem 1.2rem; max-width: 1560px; }
        section[data-testid="stSidebar"] {
          background: linear-gradient(180deg, #04111e 0%, #030913 100%);
          border-right: 1px solid var(--line);
        }
        section[data-testid="stSidebar"] .block-container { padding-top: 1rem; }
        .brand-lockup {
          border-bottom: 1px solid rgba(55, 96, 129, .6);
          padding: .25rem 0 1rem;
        }
        .logo-mark {
          color: var(--orange);
          font-size: 2.15rem;
          font-weight: 900;
          letter-spacing: .02em;
          line-height: 1;
        }
        .logo-sub { color: #6da8d7; font-weight: 800; letter-spacing: .12em; margin-top: .25rem; }
        .nav-item, .source-card {
          border: 1px solid transparent;
          border-radius: 8px;
          padding: .82rem .9rem;
          color: #d7e3ef;
          background: rgba(255,255,255,.025);
          margin-bottom: .55rem;
          font-size: .92rem;
        }
        .nav-item.active {
          color: var(--cyan);
          border-color: #2b6883;
          background: linear-gradient(90deg, rgba(36,215,238,.16), rgba(36,215,238,.03));
          box-shadow: inset 3px 0 0 var(--cyan);
          font-weight: 800;
        }
        .source-card {
          border-color: var(--line);
          background: rgba(6,17,31,.72);
          padding: .9rem;
        }
        .dot {
          display: inline-block;
          width: .55rem;
          height: .55rem;
          border-radius: 50%;
          background: var(--green);
          box-shadow: 0 0 10px rgba(61,214,109,.8);
          margin-right: .45rem;
        }
        .topbar {
          display: grid;
          grid-template-columns: minmax(310px, 1fr) 370px 540px;
          gap: .85rem;
          margin-bottom: .8rem;
        }
        .hero-title {
          border: 1px solid rgba(32,58,84,.7);
          border-radius: 8px;
          padding: .9rem 1.15rem;
          background: rgba(6,17,31,.72);
        }
        .hero-title h1 {
          margin: 0;
          color: var(--orange);
          font-size: 2rem;
          letter-spacing: .02em;
        }
        .hero-title p { margin: .25rem 0 0; color: var(--text); font-size: 1.05rem; }
        .mission-card, .solar-card, .metric-card, .plot-card, .side-card, .alert-card, .bottom-strip {
          border: 1px solid var(--line);
          border-radius: 8px;
          background: linear-gradient(180deg, rgba(8,24,39,.94), rgba(4,13,24,.96));
          box-shadow: 0 14px 35px rgba(0,0,0,.22);
        }
        .mission-card {
          display: grid;
          grid-template-columns: 105px 1fr;
          align-items: center;
          gap: .8rem;
          padding: .72rem .9rem;
          min-height: 92px;
        }
        .satellite-art {
          height: 66px;
          border-radius: 7px;
          background:
            linear-gradient(135deg, transparent 39%, #c8d6e2 40%, #c8d6e2 44%, transparent 45%),
            radial-gradient(circle at 54% 54%, #f0b64a 0 13px, #596a7f 14px 24px, transparent 25px),
            linear-gradient(90deg, #245e8a 0 34%, transparent 34% 66%, #245e8a 66%);
          border: 1px solid rgba(71,105,136,.75);
        }
        .mission-card b { color: var(--cyan); font-size: 1.05rem; }
        .mission-card span { color: #dce8f3; display: block; font-size: .85rem; margin-top: .2rem; }
        .solar-card {
          min-height: 92px;
          padding: .78rem 1rem;
          display: grid;
          grid-template-columns: 150px 1fr;
          gap: .75rem;
          overflow: hidden;
          position: relative;
        }
        .solar-card:after {
          content: "";
          position: absolute;
          right: -30px;
          top: -32px;
          width: 150px;
          height: 150px;
          border-radius: 50%;
          background: radial-gradient(circle, #ffe27a 0 10%, #ff911f 32%, #b33216 56%, transparent 67%);
          box-shadow: 0 0 38px rgba(255,123,35,.7);
        }
        .clock { font-size: 1.05rem; color: var(--text); }
        .live { color: var(--green); font-weight: 800; font-size: .8rem; margin-top: .28rem; }
        .orbit-line { align-self: center; height: 1px; background: linear-gradient(90deg, transparent, #427093, transparent); position: relative; z-index: 1; }
        .orbit-line:before { content: ""; position: absolute; left: 45%; top: -4px; width: 8px; height: 8px; border-radius: 50%; background: var(--cyan); box-shadow: 0 0 14px var(--cyan); }
        .metric-grid {
          display: grid;
          grid-template-columns: 1.45fr 1.2fr 1fr 1fr;
          gap: .85rem;
          margin-bottom: .85rem;
        }
        .metric-card { padding: 1rem 1.1rem; min-height: 138px; position: relative; overflow: hidden; }
        .metric-title, .panel-title {
          font-size: .95rem;
          font-weight: 800;
          color: var(--text);
          letter-spacing: .03em;
          text-transform: uppercase;
        }
        .info-pill {
          float: right;
          width: 21px;
          height: 21px;
          border-radius: 50%;
          border: 1px solid #48647f;
          color: #a9bad0;
          text-align: center;
          line-height: 19px;
          font-size: .78rem;
        }
        .health-layout { display: grid; grid-template-columns: 168px 1fr; gap: .9rem; align-items: center; }
        .gauge-ring {
          width: 142px;
          height: 142px;
          border-radius: 50%;
          background: conic-gradient(var(--orange) 0deg 302deg, rgba(255,157,27,.17) 302deg 360deg);
          display: grid;
          place-items: center;
          margin-top: .7rem;
        }
        .gauge-ring div {
          width: 104px;
          height: 104px;
          border-radius: 50%;
          background: var(--panel);
          display: grid;
          place-items: center;
          color: var(--yellow);
          font-size: 2.55rem;
          font-weight: 900;
        }
        .risk-word { color: var(--orange); font-size: 1.65rem; font-weight: 900; margin-top: .75rem; }
        .status-word { color: var(--red); font-size: 1.8rem; font-weight: 900; margin-top: 1.05rem; }
        .shield {
          width: 78px;
          height: 86px;
          margin: 1.1rem 0 0 .4rem;
          border: 5px solid var(--red);
          border-radius: 22px 22px 32px 32px;
          box-shadow: 0 0 28px rgba(255,87,87,.55);
        }
        .risk-meter {
          height: 102px;
          margin-top: .9rem;
          border-radius: 102px 102px 0 0;
          background: conic-gradient(from 270deg at 50% 100%, #22a87a 0deg 38deg, #ffd33d 38deg 96deg, #ff5757 96deg 180deg, transparent 180deg);
          position: relative;
        }
        .risk-meter:after {
          content: "";
          position: absolute;
          left: 49%;
          bottom: 0;
          width: 5px;
          height: 76px;
          background: #edf6ff;
          transform: rotate(48deg);
          transform-origin: bottom center;
          border-radius: 3px;
        }
        .window-value { color: var(--yellow); font-size: 1.45rem; font-weight: 900; margin-top: 1.2rem; }
        .content-grid {
          display: grid;
          grid-template-columns: minmax(0, 1.75fr) minmax(360px, .95fr);
          gap: .85rem;
        }
        .plot-card { padding: .95rem 1rem .6rem; margin-bottom: .85rem; }
        .plot-head {
          display: flex;
          justify-content: space-between;
          gap: 1rem;
          align-items: start;
          margin-bottom: .35rem;
        }
        .plot-sub { color: #c5d2df; font-size: .84rem; margin-top: .2rem; }
        .live-value { color: #e7f3ff; font-size: .86rem; }
        .side-card { padding: 1rem 1.1rem; margin-bottom: .85rem; }
        .prob-row {
          display: grid;
          grid-template-columns: 36px 1fr 54px;
          align-items: center;
          gap: .72rem;
          margin: 1rem 0;
        }
        .sun-dot {
          width: 25px;
          height: 25px;
          border-radius: 50%;
          background: var(--orange);
          box-shadow: 0 0 0 5px rgba(255,157,27,.12), 0 0 18px rgba(255,157,27,.9);
        }
        .bar-track { height: 8px; border: 1px solid #566879; border-radius: 8px; overflow: hidden; }
        .bar-fill { height: 100%; border-radius: 8px; }
        .prob-value { font-size: 1.55rem; font-weight: 900; text-align: right; }
        .summary-grid { display: grid; grid-template-columns: 1fr 1fr; gap: .45rem; margin-top: .75rem; }
        .mini-box { border: 1px solid var(--line); border-radius: 8px; padding: .75rem; background: rgba(255,255,255,.025); }
        .mini-label { color: var(--muted); font-size: .76rem; }
        .mini-value { color: var(--orange); font-size: 1.65rem; font-weight: 900; margin-top: .25rem; }
        .alert-card {
          border-color: rgba(255,87,87,.82);
          background: linear-gradient(180deg, rgba(92,22,21,.95), rgba(31,11,16,.96));
          padding: 1rem 1.1rem;
        }
        .alert-title { color: #ff7a72; font-weight: 900; font-size: 1.05rem; }
        .alert-main { color: #fff; font-size: 1.2rem; margin-top: .75rem; }
        .alert-sub { color: #f0bcc0; font-size: .84rem; margin-top: .25rem; }
        .bottom-strip {
          display: grid;
          grid-template-columns: 1.1fr .9fr 1fr;
          gap: .8rem;
          padding: .72rem 1rem;
          color: #d7e3ef;
        }
        .strip-item { text-align: center; border-right: 1px solid rgba(57,91,119,.65); }
        .strip-item:last-child { border-right: none; }
        .muted { color: var(--muted); }
        .orange { color: var(--orange); }
        .yellow { color: var(--yellow); }
        .red { color: var(--red); }
        .green { color: var(--green); }
        .cyan { color: var(--cyan); }
        .purple { color: var(--purple); }
        @media (max-width: 1100px) {
          .topbar, .metric-grid, .content-grid, .bottom-strip { grid-template-columns: 1fr; }
          .solar-card { grid-template-columns: 1fr; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def demo_data() -> pd.DataFrame:
    rng = np.random.default_rng(18)
    times = pd.date_range(end=pd.Timestamp.utcnow().floor("min"), periods=360, freq="min")
    x = np.linspace(0, 1, len(times))
    activity = np.clip((x - 0.43) * 2.7, 0, None)
    soft = 8e-9 + 7e-8 * np.sin(x * 9 * np.pi) ** 2 + activity**2 * 3.4e-5
    soft += rng.normal(0, 1.5e-8, len(times))
    soft[205:208] += [2e-7, 7e-7, 2.5e-7]
    hard = 1.5e-8 + 5e-8 * np.sin(x * 17 * np.pi) ** 2 + activity**2.4 * 1.2e-5
    hard += rng.normal(0, 2.2e-8, len(times))
    hard[205:209] += [1e-7, 5e-7, 2e-7, 1e-7]
    return pd.DataFrame({"timestamp": times, "soft_xray": np.clip(soft, 1e-10, None), "hard_xray": np.clip(hard, 1e-10, None)})


def save_uploaded_model(uploaded_file) -> Path:
    model_path = ROOT / "models" / "_uploaded_model.pt"
    model_path.parent.mkdir(exist_ok=True)
    model_path.write_bytes(uploaded_file.getvalue())
    return model_path


def train_from_features(features: pd.DataFrame) -> dict:
    window = min(120, max(10, len(features) // 3))
    dataset = XrayWindowDataset(features, window_size=window)
    loader = DataLoader(dataset, batch_size=8, shuffle=True)
    model = SolarFlareTemporalModel(input_size=len(features.columns) - 1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    bce, ce, mse = nn.BCELoss(), nn.CrossEntropyLoss(), nn.MSELoss()
    for _ in range(2):
        for x, y in loader:
            out = model(x)
            loss = bce(out["occurrence"], y["occurrence"]) + ce(out["class_logits"], y["class"]) + 0.001 * mse(
                out["time_to_flare"], y["time_to_flare"]
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    trained_path = ROOT / "models" / "flare_model.pt"
    trained_path.parent.mkdir(exist_ok=True)
    torch.save(model.state_dict(), trained_path)
    return predict_with_model(features, trained_path, window_size=window)


def risk_details(summary: dict) -> tuple[str, str, str]:
    risk = str(summary["risk"])
    if risk.startswith("High"):
        return "HIGH RISK", "Active region unstable. Flaring likely.", "High probability of M-Class flare"
    if risk.startswith("Moderate"):
        return "ELEVATED", "X-ray activity is rising. Continue monitoring.", "Moderate probability of C/M-Class flare"
    if risk.startswith("Low"):
        return "LOW RISK", "Current X-ray activity is stable.", "Low immediate flare probability"
    return "NO DATA", "Upload mission data to begin analysis.", "No active alert"


def plot_curve(frame: pd.DataFrame, column: str, title: str, subtitle: str, color: str) -> None:
    y = frame[column].replace(0, np.nan).dropna()
    live = float(y.iloc[-1]) if not y.empty else 0.0
    st.markdown(
        f"""
        <div class="plot-card">
          <div class="plot-head">
            <div>
              <div class="panel-title">{title} <span class="info-pill">i</span></div>
              <div class="plot-sub">{subtitle}</div>
            </div>
            <div class="live-value"><span class="dot"></span>Live&nbsp;&nbsp;{live:.2e} cts/s</div>
          </div>
        """,
        unsafe_allow_html=True,
    )
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=frame["timestamp"],
            y=frame[column].clip(lower=1e-10),
            mode="lines",
            line=dict(color=color, width=2),
            fill="tozeroy",
            fillcolor="rgba(188,97,255,.22)" if color == "#bc61ff" else "rgba(36,215,238,.20)",
            name=title,
        )
    )
    now_x = frame["timestamp"].iloc[int(len(frame) * 0.56)] if len(frame) else None
    if now_x is not None:
        fig.add_vline(x=now_x, line_width=1, line_dash="dot", line_color="#b9c5d2")
        fig.add_annotation(x=now_x, y=1, yref="paper", text="Now", showarrow=False, xanchor="left", font=dict(color="#edf6ff"))
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=270,
        margin=dict(l=12, r=12, t=8, b=30),
        xaxis=dict(title="Time (UTC)", gridcolor="rgba(84,112,139,.18)"),
        yaxis=dict(title="W/m3", type="log", gridcolor="rgba(84,112,139,.22)"),
        showlegend=False,
    )
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
    st.markdown("</div>", unsafe_allow_html=True)


inject_css()

with st.sidebar:
    st.markdown(
        """
        <div class="brand-lockup">
          <div class="logo-mark">ISRO</div>
          <div class="logo-sub">ADITYA-L1</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    for item, active in [
        ("DASHBOARD", True),
        ("SOLAR MONITOR", False),
        ("FLARE PREDICTION", False),
        ("ALERTS", False),
        ("HISTORY", False),
        ("REPORTS", False),
        ("ABOUT MISSION", False),
        ("SETTINGS", False),
    ]:
        st.markdown(f'<div class="nav-item {"active" if active else ""}">{item}</div>', unsafe_allow_html=True)

    st.markdown(
        """
        <div class="source-card">
          <div class="cyan" style="font-weight:800;margin-bottom:.6rem;">DATA SOURCES</div>
          <div><span class="dot"></span><span class="purple">SoLEXS</span><br><span class="muted">Soft X-ray Spectrometer</span></div>
          <br>
          <div><span class="dot"></span><span class="cyan">HEL1OS</span><br><span class="muted">Hard X-ray Spectrometer</span></div>
          <hr style="border-color:#203a54;border-width:1px 0 0;margin:1rem 0;">
          <div><span class="dot"></span>L1 ORBIT CONNECTION<br><span class="green" style="font-weight:800;margin-left:1rem;">NOMINAL</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.caption("Upload and model controls")
    mode = st.radio("Model mode", ["Demo heuristic", "Train lightweight model", "Run inference"], index=0)
    model_file = st.file_uploader("Optional trained model (.pt)", type=["pt"]) if mode == "Run inference" else None
    uploads = st.file_uploader(
        "Mission data files",
        type=["zip", "fits", "fit", "gz", "csv", "h5", "hdf5"],
        accept_multiple_files=True,
    )

if uploads:
    try:
        aligned = load_uploaded_files(uploads)
        data_label = "Uploaded mission data"
    except Exception as exc:
        st.error(f"Could not read uploaded files: {exc}")
        aligned = demo_data()
        data_label = "Demo data"
else:
    aligned = demo_data()
    data_label = "Demo data"

features = build_features(aligned)
summary = summarize_risk(features)

if mode == "Train lightweight model":
    if len(features) < 30:
        st.warning("Upload a longer lightcurve for training. Showing heuristic prediction.")
    elif st.sidebar.button("Train on uploaded data"):
        with st.spinner("Training compact temporal model..."):
            summary = train_from_features(features)
        st.success("Trained model saved to models/flare_model.pt")
elif mode == "Run inference" and model_file is not None:
    summary = predict_with_model(features, save_uploaded_model(model_file))

status_word, status_text, alert_main = risk_details(summary)
health = int(round(float(summary["occurrence_probability"])))
probs = summary["class_probabilities"]
now_utc = pd.Timestamp.utcnow().strftime("%H:%M:%S UTC")
today_utc = pd.Timestamp.utcnow().strftime("%d %b %Y")

st.markdown(
    f"""
    <div class="topbar">
      <div class="hero-title">
        <h1>SURYARAKSHAK</h1>
        <p>AI-Powered Solar Flare Early Warning System</p>
      </div>
      <div class="mission-card">
        <div class="satellite-art"></div>
        <div><b>ADITYA-L1</b><span>India's First Solar Mission<br>at Lagrange Point L1</span></div>
      </div>
      <div class="solar-card">
        <div>
          <div class="clock">{now_utc}</div>
          <div class="muted">{today_utc}</div>
          <div class="live"><span class="dot"></span>LIVE</div>
        </div>
        <div class="orbit-line"></div>
      </div>
    </div>

    <div class="metric-grid">
      <div class="metric-card">
        <div class="metric-title">SOLAR HEALTH INDEX <span class="info-pill">i</span></div>
        <div class="health-layout">
          <div class="gauge-ring"><div>{health}</div></div>
          <div><div class="risk-word">{status_word}</div><div class="muted">Solar activity estimate from X-ray trend</div></div>
        </div>
      </div>
      <div class="metric-card">
        <div class="metric-title">CURRENT STATUS <span class="info-pill">i</span></div>
        <div style="display:grid;grid-template-columns:92px 1fr;gap:.9rem;align-items:center;">
          <div class="shield"></div>
          <div><div class="status-word">{status_word}</div><div class="muted">{status_text}</div></div>
        </div>
      </div>
      <div class="metric-card">
        <div class="metric-title">NEXT 6 HOURS RISK <span class="info-pill">i</span></div>
        <div class="risk-meter"></div>
        <div style="text-align:center;margin-top:-.2rem;"><b class="orange">{status_word}</b><br><span class="red">{summary['occurrence_probability']}%</span></div>
      </div>
      <div class="metric-card">
        <div class="metric-title">EXPECTED WINDOW <span class="info-pill">i</span></div>
        <div class="window-value">{summary['time_window']}</div>
        <div class="muted">Most probable flare occurrence</div>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

left, right = st.columns([1.75, 1])

with left:
    plot_curve(aligned, "soft_xray", "SOLEXS - SOFT X-RAY FLUX", "Energy Range: 1 - 30 keV", "#bc61ff")
    plot_curve(aligned, "hard_xray", "HEL1OS - HARD X-RAY FLUX", "Energy Range: 10 - 150 keV", "#24d7ee")

with right:
    st.markdown(
        f"""
        <div class="side-card">
          <div class="panel-title">FLARE PROBABILITIES <span class="info-pill">i</span></div>
          <div class="prob-row">
            <div class="sun-dot" style="background:#ff5757"></div>
            <div>X-Class Flare<div class="bar-track"><div class="bar-fill" style="width:{probs['X']}%;background:#ff5757"></div></div></div>
            <div class="prob-value red">{probs['X']}%</div>
          </div>
          <div class="prob-row">
            <div class="sun-dot"></div>
            <div>M-Class Flare<div class="bar-track"><div class="bar-fill" style="width:{probs['M']}%;background:#ff9d1b"></div></div></div>
            <div class="prob-value orange">{probs['M']}%</div>
          </div>
          <div class="prob-row">
            <div class="sun-dot" style="background:#ffd33d"></div>
            <div>C-Class Flare<div class="bar-track"><div class="bar-fill" style="width:{probs['C']}%;background:#ffd33d"></div></div></div>
            <div class="prob-value yellow">{probs['C']}%</div>
          </div>
        </div>
        <div class="side-card">
          <div class="panel-title">AI PREDICTION SUMMARY <span class="info-pill">i</span></div>
          <div class="summary-grid">
            <div class="mini-box"><div class="mini-label"><span class="dot"></span>Most Likely Flare</div><div class="mini-value">{summary['likely_class']}</div></div>
            <div class="mini-box"><div class="mini-label">Confidence</div><div class="mini-value green">{summary['confidence']}%</div></div>
          </div>
          <p class="muted" style="margin-bottom:0;">Model: Hybrid heuristic + temporal PyTorch<br>Last Updated: {now_utc}</p>
        </div>
        <div class="alert-card">
          <div class="alert-title">ACTIVE ALERT</div>
          <div class="alert-main">{alert_main}</div>
          <div class="alert-sub">Conditions are estimated from uploaded soft and hard X-ray curves.</div>
          <hr style="border-color:rgba(255,120,120,.35);border-width:1px 0 0;margin:1rem 0;">
          <div><span class="muted">Alert Level:</span> <span class="orange">{status_word}</span><span style="float:right" class="muted">Source: {data_label}</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown(
    f"""
    <div class="bottom-strip">
      <div class="strip-item"><span class="cyan">O</span>&nbsp;&nbsp;Location: L1 Point (1.5 million km from Earth)</div>
      <div class="strip-item"><span class="cyan">~</span>&nbsp;&nbsp;Data Latency: ~ 8 sec</div>
      <div class="strip-item"><span class="green">OK</span>&nbsp;&nbsp;System Status: <span class="green">NOMINAL</span></div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.download_button(
    "Download processed CSV",
    data=features.to_csv(index=False),
    file_name="processed_xray_features.csv",
    mime="text/csv",
)
