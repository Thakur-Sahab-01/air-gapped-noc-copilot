"""
Air-Gapped Predictive NOC Copilot — Dashboard
Run:  streamlit run dashboard.py
"""
import os
import sys

# ── Add src/ to path so all modules are importable from project root ────────
SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "src")
sys.path.insert(0, SRC)

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from copilot        import Copilot
from explain        import CAUSE_DISPLAY_NAMES, FailureExplainer
from knowledge_base import KnowledgeBase
from simulate       import TelemetryStream

# ── Constants ────────────────────────────────────────────────────────────────
MODELS_DIR   = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
RISK_COLOR   = {"critical": "#C0392B", "elevated": "#D35400", "normal": "#27AE60"}
RISK_BG      = {"critical": "#FDECEA", "elevated": "#FEF0E6", "normal": "#E9F7EF"}
RISK_BORDER  = {"critical": "#E74C3C", "elevated": "#E67E22", "normal": "#2ECC71"}

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Air-Gapped NOC Copilot",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS for a professional look ──────────────────────────────────────
st.markdown("""
<style>
    .block-container { padding-top: 1rem; padding-bottom: 0.5rem; }
    .risk-badge {
        padding: 14px 18px; border-radius: 10px; border-left: 5px solid;
        margin-bottom: 12px;
    }
    .metric-card {
        background: #F8F9FA; border-radius: 8px; padding: 12px 16px;
        border: 1px solid #E9ECEF; text-align: center;
    }
    .airgap-badge {
        background: #E8F5E9; color: #1B5E20; padding: 8px 14px;
        border-radius: 6px; border: 1px solid #A5D6A7;
        font-weight: 600; font-size: 0.85rem; text-align: center;
    }
</style>
""", unsafe_allow_html=True)


# ── Cached resources ─────────────────────────────────────────────────────────
@st.cache_resource
def load_explainers():
    return {
        "target_30min":  FailureExplainer("target_30min",  MODELS_DIR),
        "target_240min": FailureExplainer("target_240min", MODELS_DIR),
    }


@st.cache_resource
def load_kb():
    return KnowledgeBase()


def get_stream() -> TelemetryStream:
    if "stream" not in st.session_state:
        st.session_state.stream = TelemetryStream()
    return st.session_state.stream


# ── Guard: models must exist ─────────────────────────────────────────────────
if not os.path.exists(os.path.join(MODELS_DIR, "model_target_30min.joblib")):
    st.error(
        "**Trained models not found.** Run the setup first:\n\n"
        "```bash\ncd src\npython synthetic_data.py\npython train_model.py\n```\n\n"
        "Or just run:  `python setup_pipeline.py`"
    )
    st.stop()

explainers = load_explainers()
kb         = load_kb()
stream     = get_stream()

if "feedback_log" not in st.session_state:
    st.session_state.feedback_log = []


# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown('<div class="airgap-badge">🛡️ AIR-GAPPED MODE — ACTIVE<br>Zero outbound network calls</div>',
                unsafe_allow_html=True)
    st.divider()

    st.markdown("#### ⚙️ Settings")
    horizon = st.radio(
        "Prediction horizon",
        options=["target_30min", "target_240min"],
        format_func=lambda h: "⚡ Next 30 minutes" if h == "target_30min" else "🕐 Next 4 hours",
        index=1,
    )

    backend = st.radio(
        "Copilot backend",
        options=["template", "ollama"],
        format_func=lambda b: "📝 Template (offline, instant)" if b == "template" else "🤖 Ollama LLM (local)",
        index=0,
        help="Template is always available offline. Ollama needs `ollama pull llama3.2` once.",
    )
    ollama_model = "llama3.2"
    if backend == "ollama":
        ollama_model = st.text_input("Ollama model", value="llama3.2")

    st.divider()
    st.markdown("#### 🎛️ Simulation")
    st.caption(f"Simulated time:  **{stream.current_time().strftime('%Y-%m-%d %H:%M')}**")
    progress_val = stream.cursor / max(stream.total_steps() - 1, 1)
    st.progress(progress_val)

    c1, c2 = st.columns(2)
    if c1.button("⏩ +1 hour", use_container_width=True):
        stream.advance(12)
        st.rerun()
    if c2.button("🔄 Reset", use_container_width=True):
        st.session_state.stream      = TelemetryStream()
        st.session_state.feedback_log = []
        st.rerun()
    if st.button("⏩⏩ +6 hours", use_container_width=True):
        stream.advance(72)
        st.rerun()

    st.divider()
    st.markdown("#### 🚨 Inject Failure (Demo)")
    st.caption("Simulate a failure signature live so judges can watch the model react.")
    with st.form("inject_form", clear_on_submit=True):
        inj_link  = st.selectbox("Link", options=stream.link_ids)
        inj_cause = st.selectbox(
            "Root cause",
            options=list(CAUSE_DISPLAY_NAMES.keys())[:-1],    # exclude "unclassified"
            format_func=lambda c: CAUSE_DISPLAY_NAMES[c],
        )
        if st.form_submit_button("🔥 Inject + Advance", use_container_width=True):
            stream.inject_failure(inj_link, inj_cause, steps_to_failure=8)
            stream.advance(6)
            st.rerun()

copilot = Copilot(kb, backend=backend, ollama_model=ollama_model)


# ══════════════════════════════════════════════════════════════════════════════
# HEADER
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("## 🛡️ Air-Gapped Predictive NOC Copilot")
st.markdown(
    "MPLS/SD-WAN failure prediction · SHAP-grounded root-cause analysis · "
    "Local LLM narrative · **Zero network calls at inference time**"
)
st.divider()


# ══════════════════════════════════════════════════════════════════════════════
# COMPUTE EXPLANATIONS FOR ALL LINKS
# ══════════════════════════════════════════════════════════════════════════════
explainer = explainers[horizon]
snapshot  = stream.snapshot_with_features()

table_rows   = []
explanations = {}
for _, row in snapshot.iterrows():
    ex = explainer.explain(row)
    explanations[row.link_id] = ex
    table_rows.append({
        "Link":        row.link_id,
        "Tier":        row.tier.capitalize(),
        "Risk":        ex.risk_level,
        "P(failure)":  ex.probability,
        "Root cause":  ex.root_cause_display,
        "Confidence":  ex.confidence,
    })

overview = (pd.DataFrame(table_rows)
            .sort_values("P(failure)", ascending=False)
            .reset_index(drop=True))

n_critical = int((overview.Risk == "critical").sum())
n_elevated = int((overview.Risk == "elevated").sum())
n_normal   = int((overview.Risk == "normal").sum())

# ── KPI bar ─────────────────────────────────────────────────────────────────
k1, k2, k3, k4 = st.columns(4)
k1.metric("🔗 Links monitored", len(overview))
k2.metric("🔴 Critical",  n_critical,  delta=None)
k3.metric("🟠 Elevated",  n_elevated,  delta=None)
k4.metric("🟢 Normal",    n_normal,    delta=None)


# ── Risk overview table ──────────────────────────────────────────────────────
st.markdown("### 📊 Link Risk Overview")


def _style_risk(val):
    c  = RISK_COLOR.get(val,  "#000000")
    bg = RISK_BG.get(val,    "#FFFFFF")
    return f"background-color:{bg}; color:{c}; font-weight:600"


styled = (overview.style
          .map(_style_risk, subset=["Risk"])
          .format({"P(failure)": "{:.1%}", "Confidence": "{:.0%}"}))
st.dataframe(styled, use_container_width=True, hide_index=True, height=280)


# ══════════════════════════════════════════════════════════════════════════════
# DETAIL PANEL
# ══════════════════════════════════════════════════════════════════════════════
st.divider()
st.markdown("### 🔍 Link Detail & Copilot Briefing")

# Default to the highest-risk link
default_link   = overview.iloc[0]["Link"] if len(overview) else stream.link_ids[0]
default_idx    = stream.link_ids.index(default_link)
selected_link  = st.selectbox("Select link", options=stream.link_ids, index=default_idx)

ex      = explanations[selected_link]
history = stream.history_for_link(selected_link, n=48)

col_left, col_right = st.columns([6, 4])

# ── LEFT: charts ─────────────────────────────────────────────────────────────
with col_left:
    # Chart 1: Latency / jitter / packet loss
    fig1 = go.Figure()
    fig1.add_trace(go.Scatter(
        x=history.timestamp, y=history.latency_ms,
        name="Latency (ms)", line=dict(color="#2980B9", width=2)))
    fig1.add_trace(go.Scatter(
        x=history.timestamp, y=history.jitter_ms,
        name="Jitter (ms)", line=dict(color="#8E44AD", width=1.5, dash="dot")))
    fig1.add_trace(go.Scatter(
        x=history.timestamp, y=history.packet_loss_pct,
        name="Loss (%)", line=dict(color="#E74C3C", width=2),
        yaxis="y2"))
    fig1.update_layout(
        height=240, margin=dict(l=5,r=5,t=30,b=5),
        title=dict(text=f"{selected_link} — Latency / Jitter / Loss", font=dict(size=13)),
        legend=dict(orientation="h", y=1.12, font=dict(size=11)),
        yaxis=dict(title="ms"),
        yaxis2=dict(title="loss %", overlaying="y", side="right", showgrid=False),
        hovermode="x unified",
    )
    st.plotly_chart(fig1, use_container_width=True)

    # Chart 2: Utilisation / CPU / temperature
    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(
        x=history.timestamp, y=history.bandwidth_util_pct,
        name="BW util %", line=dict(color="#27AE60", width=2)))
    fig2.add_trace(go.Scatter(
        x=history.timestamp, y=history.cpu_util_pct,
        name="CPU util %", line=dict(color="#D35400", width=1.5, dash="dash")))
    fig2.add_trace(go.Scatter(
        x=history.timestamp, y=history.device_temp_c,
        name="Temp °C", line=dict(color="#7F8C8D", width=1.5, dash="dot"),
        yaxis="y2"))
    fig2.update_layout(
        height=220, margin=dict(l=5,r=5,t=30,b=5),
        title=dict(text="Utilisation / CPU / Temperature", font=dict(size=13)),
        legend=dict(orientation="h", y=1.12, font=dict(size=11)),
        yaxis=dict(title="%"),
        yaxis2=dict(title="°C", overlaying="y", side="right", showgrid=False),
        hovermode="x unified",
    )
    st.plotly_chart(fig2, use_container_width=True)

    # Chart 3: SHAP attribution bar
    feats = ex.top_features[:6][::-1]
    colors = [RISK_COLOR["critical"] if v > 0 else "#2980B9" for _, v, _ in feats]
    fig3 = go.Figure(go.Bar(
        x=[v for _, v, _ in feats],
        y=[f for f, _, _ in feats],
        orientation="h",
        marker_color=colors,
        text=[f"{v:+.3f}" for _, v, _ in feats],
        textposition="outside",
    ))
    fig3.update_layout(
        height=220, margin=dict(l=5,r=5,t=30,b=5),
        title=dict(text="SHAP attribution — top features (red=risk-increasing)", font=dict(size=13)),
        xaxis=dict(title="SHAP value"),
    )
    st.plotly_chart(fig3, use_container_width=True)

# ── RIGHT: risk badge + copilot ──────────────────────────────────────────────
with col_right:
    # Risk badge
    bc = RISK_BORDER.get(ex.risk_level, "#000")
    bg = RISK_BG.get(ex.risk_level, "#FFF")
    fc = RISK_COLOR.get(ex.risk_level, "#000")
    h_label = "30 min" if horizon == "target_30min" else "4 hrs"
    st.markdown(
        f"""<div class="risk-badge" style="background:{bg};border-color:{bc}">
            <span style="font-size:1.4rem;font-weight:700;color:{fc}">
                {ex.risk_level.upper()} RISK
            </span><br>
            <b>P(failure ≤ {h_label})</b> = {ex.probability:.1%}<br>
            <b>Root cause</b>: {ex.root_cause_display}<br>
            <b>Confidence</b>: {ex.confidence:.0%}
        </div>""",
        unsafe_allow_html=True,
    )

    # Copilot briefing
    st.markdown("**🤖 Copilot briefing**")
    with st.spinner("Generating…"):
        result = copilot.brief(selected_link, ex)

    if ex.risk_level == "critical":
        st.error(result.narrative)
    elif ex.risk_level == "elevated":
        st.warning(result.narrative)
    else:
        st.info(result.narrative)

    if result.fallback_reason:
        st.caption(f"⚠️ Ollama unreachable — using template fallback.")

    # Recommended action
    st.markdown("**🔧 Recommended action**")
    st.markdown(f"> {ex.recommended_action}")

    st.divider()

    # Operator feedback
    st.markdown("**📋 Operator feedback**")
    fb1, fb2 = st.columns(2)
    if fb1.button("✅ Confirm", use_container_width=True, key="confirm_btn"):
        st.session_state.feedback_log.append({
            "time":            stream.current_time().strftime("%Y-%m-%d %H:%M"),
            "link":            selected_link,
            "predicted_cause": ex.root_cause,
            "verdict":         "confirmed",
            "probability":     f"{ex.probability:.1%}",
        })
        st.toast("✅ Confirmed — logged.")
    if fb2.button("❌ Reject", use_container_width=True, key="reject_btn"):
        st.session_state.feedback_log.append({
            "time":            stream.current_time().strftime("%Y-%m-%d %H:%M"),
            "link":            selected_link,
            "predicted_cause": ex.root_cause,
            "verdict":         "rejected",
            "probability":     f"{ex.probability:.1%}",
        })
        st.toast("❌ Rejected — logged.")

    # Both-horizon probability comparison
    st.divider()
    st.markdown("**⏱️ Risk across horizons**")
    ex30  = explainers["target_30min"].explain(snapshot[snapshot.link_id == selected_link].iloc[0])
    ex240 = explainers["target_240min"].explain(snapshot[snapshot.link_id == selected_link].iloc[0])
    fig_hz = go.Figure(go.Bar(
        x=["30 min", "4 hours"],
        y=[ex30.probability, ex240.probability],
        marker_color=[RISK_COLOR.get(ex30.risk_level, "#888"),
                      RISK_COLOR.get(ex240.risk_level, "#888")],
        text=[f"{ex30.probability:.1%}", f"{ex240.probability:.1%}"],
        textposition="outside",
    ))
    fig_hz.update_layout(
        height=180, margin=dict(l=5,r=5,t=10,b=30),
        yaxis=dict(range=[0, 1.05], tickformat=".0%"),
        showlegend=False,
    )
    st.plotly_chart(fig_hz, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# FEEDBACK LOG
# ══════════════════════════════════════════════════════════════════════════════
with st.expander(f"📂 Operator feedback log  ({len(st.session_state.feedback_log)} entries)"):
    if st.session_state.feedback_log:
        log_df = pd.DataFrame(st.session_state.feedback_log)
        st.dataframe(log_df, use_container_width=True, hide_index=True)
        st.caption(
            "In production, confirmed/rejected diagnoses feed back into periodic "
            "local retraining — still zero data leaving the air-gapped boundary."
        )
    else:
        st.caption("No feedback yet. Use the Confirm / Reject buttons above.")


# ── Footer ────────────────────────────────────────────────────────────────────
st.divider()
st.caption(
    "All inference, SHAP attribution, root-cause mapping, and narrative generation "
    "run entirely on this machine.  "
    "No telemetry, model inputs, or outputs cross a network boundary at any point."
)
