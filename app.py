import streamlit as st
import pandas as pd
import requests
import random
import json
import re
import time
import tempfile
import numpy as np
from datetime import datetime
from gtts import gTTS
import whisper
from streamlit_autorefresh import st_autorefresh

# ══════════════════════════════════════════════
# CONFIG
# ══════════════════════════════════════════════
MODEL        = "phi3"
OLLAMA_URL   = "http://localhost:11434/api/generate"
LLM_TIMEOUT  = 15

CPU_THRESHOLD          = 90
ERROR_THRESHOLD        = 2
LATENCY_THRESHOLD      = 400
CPU_WARN_THRESHOLD     = 75
LATENCY_WARN_THRESHOLD = 300

st.set_page_config(
    page_title="Incident Copilot",
    page_icon="🛰",
    layout="wide",
    initial_sidebar_state="expanded",
)

st_autorefresh(interval=5000, key="autorefresh")

# ══════════════════════════════════════════════
# STYLES
# ══════════════════════════════════════════════
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@300;400;600;700&family=Syne:wght@400;700;800&display=swap');
:root {
    --bg:#080c14; --surface:#0d1420; --border:#1c2a3a;
    --accent:#00d4ff; --accent2:#ff4d6d; --warn:#f59e0b; --ok:#10b981;
    --text:#c8d8e8; --muted:#4a6070;
    --user-bg:#0a2a4a; --ai-bg:#0d1a28;
    --font-mono:'JetBrains Mono',monospace; --font-ui:'Syne',sans-serif;
}
html,body,[data-testid="stAppViewContainer"]{background:var(--bg)!important;font-family:var(--font-mono);color:var(--text);}
[data-testid="stSidebar"]{background:var(--surface)!important;border-right:1px solid var(--border);}

.copilot-header{font-family:var(--font-ui);font-size:2rem;font-weight:800;letter-spacing:-0.03em;color:#fff;line-height:1;margin-bottom:2px;}
.copilot-sub{font-family:var(--font-mono);font-size:0.7rem;color:var(--accent);letter-spacing:0.15em;text-transform:uppercase;margin-bottom:20px;}

.metric-grid{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:16px 0;}
.metric-card{background:var(--surface);border:1px solid var(--border);border-radius:8px;padding:14px 16px;position:relative;overflow:hidden;}
.metric-card::before{content:'';position:absolute;top:0;left:0;right:0;height:2px;}
.metric-card.ok::before{background:var(--ok);}.metric-card.warn::before{background:var(--warn);}.metric-card.crit::before{background:var(--accent2);}.metric-card.info::before{background:var(--accent);}
.metric-label{font-size:0.62rem;letter-spacing:0.12em;text-transform:uppercase;color:var(--muted);margin-bottom:4px;}
.metric-value{font-family:var(--font-ui);font-size:1.7rem;font-weight:700;color:#fff;line-height:1;}
.metric-delta{font-size:0.65rem;color:var(--muted);margin-top:4px;}

.status-banner{border-radius:6px;padding:10px 16px;font-size:0.78rem;font-weight:600;letter-spacing:0.05em;margin:12px 0;display:flex;align-items:center;gap:10px;}
.status-critical{background:rgba(255,77,109,0.12);border:1px solid var(--accent2);color:var(--accent2);}
.status-warning{background:rgba(245,158,11,0.12);border:1px solid var(--warn);color:var(--warn);}
.status-ok{background:rgba(16,185,129,0.12);border:1px solid var(--ok);color:var(--ok);}

.anomaly-item{border-left:3px solid;padding:8px 12px;margin:5px 0;border-radius:0 6px 6px 0;font-size:0.78rem;background:rgba(0,0,0,0.3);}
.anomaly-crit{border-color:var(--accent2);color:#ffb3be;}.anomaly-warn{border-color:var(--warn);color:#fde68a;}

.predict-box{background:rgba(0,212,255,0.06);border:1px solid rgba(0,212,255,0.25);border-radius:8px;padding:12px 16px;margin:10px 0;font-size:0.75rem;}
.predict-title{font-family:var(--font-ui);font-size:0.8rem;color:var(--accent);font-weight:700;letter-spacing:0.1em;text-transform:uppercase;margin-bottom:8px;}
.conf-bar-bg{background:var(--border);border-radius:4px;height:4px;overflow:hidden;margin-top:6px;}
.conf-bar-fill{height:100%;border-radius:4px;background:linear-gradient(90deg,var(--accent),var(--ok));}

/* ── CHAT ── */
.chat-outer{
    display:flex;flex-direction:column;gap:12px;
    padding:16px;
    min-height:400px;
    max-height:520px;
    overflow-y:auto;
    background:rgba(0,0,0,0.25);
    border:1px solid var(--border);
    border-radius:10px;
    margin-bottom:12px;
    scroll-behavior:smooth;
}
.chat-outer::-webkit-scrollbar{width:4px;}
.chat-outer::-webkit-scrollbar-thumb{background:var(--border);border-radius:2px;}

.msg-row-user{display:flex;justify-content:flex-end;}
.msg-row-ai  {display:flex;justify-content:flex-start;}

.bubble-user{
    background:var(--user-bg);
    border:1px solid rgba(0,212,255,0.25);
    color:#e2f4ff;
    padding:10px 14px;
    border-radius:16px 16px 4px 16px;
    max-width:72%;
    font-size:0.83rem;
    line-height:1.55;
}
.bubble-ai{
    background:var(--ai-bg);
    border:1px solid var(--border);
    border-left:3px solid var(--accent);
    color:var(--text);
    padding:10px 14px;
    border-radius:4px 16px 16px 16px;
    max-width:78%;
    font-size:0.83rem;
    line-height:1.6;
}
.bubble-meta{font-size:0.6rem;color:var(--muted);margin-bottom:4px;letter-spacing:0.04em;}
.badge-you{color:var(--accent);font-weight:700;font-size:0.63rem;letter-spacing:0.1em;text-transform:uppercase;}
.badge-aria{color:var(--ok);font-weight:700;font-size:0.63rem;letter-spacing:0.1em;text-transform:uppercase;}

.typing-dot{display:inline-block;width:6px;height:6px;border-radius:50%;background:var(--accent);margin:0 2px;animation:blink 1.2s infinite;}
.typing-dot:nth-child(2){animation-delay:0.2s;}.typing-dot:nth-child(3){animation-delay:0.4s;}
@keyframes blink{0%,80%,100%{opacity:0.2;}40%{opacity:1;}}

.section-head{font-family:var(--font-ui);font-size:0.7rem;font-weight:700;letter-spacing:0.18em;text-transform:uppercase;color:var(--muted);margin:20px 0 10px;display:flex;align-items:center;gap:8px;}
.section-head::after{content:'';flex:1;height:1px;background:var(--border);}

div.stButton>button{background:var(--surface)!important;color:var(--accent)!important;border:1px solid var(--border)!important;font-family:var(--font-mono)!important;font-size:0.75rem!important;border-radius:6px!important;padding:6px 14px!important;transition:all 0.15s!important;}
div.stButton>button:hover{border-color:var(--accent)!important;background:rgba(0,212,255,0.07)!important;}
div.stButton>button[kind="primary"]{background:rgba(0,212,255,0.1)!important;border-color:var(--accent)!important;}
[data-testid="stTextInput"]>div>div>input{background:var(--surface)!important;border:1px solid var(--border)!important;color:var(--text)!important;font-family:var(--font-mono)!important;border-radius:6px!important;}
[data-testid="stSelectbox"]>div>div{background:var(--surface)!important;border:1px solid var(--border)!important;color:var(--text)!important;font-family:var(--font-mono)!important;}
.stTabs [data-baseweb="tab"]{font-family:var(--font-mono)!important;font-size:0.75rem!important;letter-spacing:0.08em!important;}
section[data-testid="stSidebar"] *{font-family:var(--font-mono)!important;}
</style>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════
# CACHED RESOURCES
# ══════════════════════════════════════════════
@st.cache_resource(show_spinner="Loading Whisper…")
def load_whisper_model():
    return whisper.load_model("base")

@st.cache_data(show_spinner="Loading logs…")
def load_data(path="logs.csv"):
    try:
        return pd.read_csv(path)
    except FileNotFoundError:
        st.error("❌ logs.csv not found")
        st.stop()

whisper_model = load_whisper_model()
df_all = load_data()

# ══════════════════════════════════════════════
# SESSION STATE — initialise once, never reset on rerun
# ══════════════════════════════════════════════
_defaults = {
    "chat":        [],
    "anomalies":   [],
    "predictions": [],
    "analyzed":    False,
    "auto_speak":  True,
    "df":          None,        # stored as object — never use `or` to test it
    "server":      None,
    "incident_id": None,
}
for k, v in _defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

# ══════════════════════════════════════════════
# SIMULATE
# ══════════════════════════════════════════════
def simulate_row(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return df
    r = df.iloc[-1].copy()
    r["cpu"]      = min(100, max(0,  r["cpu"]      + random.randint(-5, 12)))
    r["latency"]  = max(50,          r["latency"]  + random.randint(-30, 80))
    r["error"]    = max(0,           r["error"]    + random.randint(-1, 2))
    r["requests"] = max(0,           r["requests"] + random.randint(-20, 30))
    return pd.concat([df, pd.DataFrame([r])], ignore_index=True)

# ══════════════════════════════════════════════
# SAFE DF ACCESSOR — avoids the pandas `or` crash
# ══════════════════════════════════════════════
def safe_df(fallback: pd.DataFrame | None = None) -> pd.DataFrame:
    """Return session-state DataFrame. Never do `session_state['df'] or df`."""
    stored = st.session_state.get("df")
    if stored is not None and not stored.empty:
        return stored
    if fallback is not None and not fallback.empty:
        return fallback
    return pd.DataFrame()

# ══════════════════════════════════════════════
# VOICE
# ══════════════════════════════════════════════
def speak(text: str) -> str:
    clean = re.sub(r"[*_`#>•]", "", text)
    clean = re.sub(r"\n+", " ", clean).strip()
    tts = gTTS(clean)
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp3")
    tts.save(tmp.name)
    return tmp.name

def transcribe(audio) -> str:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as f:
        f.write(audio.read())
        path = f.name
    text = whisper_model.transcribe(path)["text"].strip()
    for spoken, num in {
        "twelve twenty":  "12:20",
        "twelve fifteen": "12:15",
        "twelve thirty":  "12:30",
        "twelve ten":     "12:10",
    }.items():
        text = text.lower().replace(spoken, num)
    return text

# ══════════════════════════════════════════════
# ANALYSIS + PREDICTION
# ══════════════════════════════════════════════
def analyze_logs(df: pd.DataFrame) -> list:
    out = []
    if df is None or df.empty:
        return out
    for _, r in df.iterrows():
        ts = r["timestamp"]
        if r["cpu"] > CPU_THRESHOLD:
            out.append({"message": f"CPU {r['cpu']:.0f}% (>{CPU_THRESHOLD}%) at {ts}", "severity": "critical"})
        if r["error"] > ERROR_THRESHOLD:
            out.append({"message": f"Errors {int(r['error'])} (>{ERROR_THRESHOLD}) at {ts}", "severity": "critical"})
        if r["latency"] > LATENCY_THRESHOLD:
            out.append({"message": f"Latency {r['latency']:.0f}ms (>{LATENCY_THRESHOLD}ms) at {ts}", "severity": "warning"})
    return out

def predict_alerts(df: pd.DataFrame) -> list:
    preds = []
    if df is None or df.empty:
        return preds
    n = min(6, len(df))
    if n < 3:
        return preds
    recent = df.tail(n).reset_index(drop=True)
    x = np.arange(n)
    for col, thr, label, unit in [
        ("cpu",     CPU_THRESHOLD,     "CPU",     "%"),
        ("latency", LATENCY_THRESHOLD, "Latency", "ms"),
        ("error",   ERROR_THRESHOLD,   "Errors",  ""),
    ]:
        if col not in recent.columns:
            continue
        vals      = recent[col].values.astype(float)
        slope     = np.polyfit(x, vals, 1)[0]
        current   = vals[-1]
        projected = current + slope * 5
        if current < thr and projected >= thr:
            ticks = max(1, int((thr - current) / slope)) if slope > 0 else "?"
            conf  = "high" if abs(slope) > 3 else "moderate"
            preds.append(
                f"[{conf} confidence] {label} projected to breach {thr}{unit} "
                f"in ~{ticks} refresh cycles (now {current:.0f}{unit}, slope {slope:+.1f}/tick)"
            )
    if "cpu" in recent.columns and "latency" in recent.columns:
        try:
            corr = float(np.corrcoef(recent["cpu"].values, recent["latency"].values)[0, 1])
            if corr > 0.8:
                preds.append(
                    f"[pattern] CPU & latency strongly correlated (r={corr:.2f}) "
                    f"— likely memory pressure or I/O saturation"
                )
        except Exception:
            pass
    return preds

# ══════════════════════════════════════════════
# SMART FALLBACK — confident, structured responses
# ══════════════════════════════════════════════
def smart_fallback(question: str, df: pd.DataFrame,
                   anomalies: list, predictions: list) -> str:
    if df is None or df.empty:
        return "⚠️ No data available. Please run Analysis first."

    q       = question.lower()
    n_crit  = sum(1 for a in anomalies if a["severity"] == "critical")
    n_warn  = sum(1 for a in anomalies if a["severity"] == "warning")
    cpu_max = float(df["cpu"].max())
    lat_max = float(df["latency"].max())
    err_sum = int(df["error"].sum())
    cpu_ts  = df.loc[df["cpu"].idxmax(),     "timestamp"]
    lat_ts  = df.loc[df["latency"].idxmax(), "timestamp"]
    lat_avg = float(df["latency"].mean())
    cpu_avg = float(df["cpu"].mean())

    # ── Severity / Is this critical? ─────────────────────────
    if re.search(r"\b(critical|serious|bad|severity|urgent|is this|how bad|how serious)\b", q):
        level  = "CRITICAL" if n_crit > 0 else "WARNING" if n_warn > 0 else "NOMINAL"
        icon   = "🔴" if n_crit > 0 else "🟡" if n_warn > 0 else "🟢"
        action = (
            "**Immediate escalation is required.** Page on-call, open a war room, and begin remediation now."
            if n_crit > 0 else
            "Escalation is not yet required, but **stay alert** — conditions may worsen quickly."
        )
        return (
            f"{icon} **Severity: {level}**\n\n"
            f"• Active anomalies: **{n_crit} critical**, **{n_warn} warning**\n"
            f"• CPU peaked at **{cpu_max:.0f}%** (threshold {CPU_THRESHOLD}%) at `{cpu_ts}`\n"
            f"• Max latency: **{lat_max:.0f}ms** (threshold {LATENCY_THRESHOLD}ms) at `{lat_ts}`\n"
            f"• Total errors: **{err_sum}**\n\n"
            f"{action}"
        )

    # ── Root cause / What's causing it ──────────────────────
    if re.search(r"\b(caus|why|reason|root|what happened|what.s happening|what.s wrong|going on)\b", q):
        parts = []
        if cpu_max > CPU_THRESHOLD:
            parts.append(f"**CPU saturation** at {cpu_max:.0f}% (`{cpu_ts}`) — {CPU_THRESHOLD}% threshold breached")
        if lat_max > LATENCY_THRESHOLD:
            parts.append(f"**Latency spike** to {lat_max:.0f}ms (`{lat_ts}`) — exceeds {LATENCY_THRESHOLD}ms SLO")
        if err_sum > ERROR_THRESHOLD:
            parts.append(f"**Error burst** — {err_sum} errors logged across the window")

        if not parts:
            return (
                "✅ **No anomalies detected.** All metrics are within normal bounds.\n\n"
                f"CPU avg {cpu_avg:.1f}%, latency avg {lat_avg:.0f}ms, errors {err_sum}."
            )

        try:
            corr = float(np.corrcoef(df["cpu"].values, df["latency"].values)[0, 1])
            corr_note = (
                f"\n\nCPU–latency correlation is **strong (r={corr:.2f})**, pointing to "
                f"**resource exhaustion** — likely a memory leak, traffic surge, or bad deployment."
                if corr > 0.6 else
                f"\n\nCPU–latency correlation is **weak (r={corr:.2f})** — the bottleneck is "
                f"likely **external**: check downstream services, DB query times, or network."
            )
        except Exception:
            corr_note = ""

        return (
            "**Root cause indicators:**\n\n"
            + "\n".join(f"• {p}" for p in parts)
            + corr_note
            + "\n\n*Next step:* Check recent deployments and run `top` / heap dump on the affected host."
        )

    # ── Fix / Remediation ────────────────────────────────────
    if re.search(r"\b(fix|resolve|solution|how|remediat|mitigat|recover|action|do i|should i)\b", q):
        steps = []
        if cpu_max > CPU_THRESHOLD:
            steps.append("**Scale out** — trigger HPA or manually add nodes to spread load")
            steps.append("**Kill runaway processes** — use `top`/`htop` to identify CPU hogs")
        if lat_max > LATENCY_THRESHOLD:
            steps.append("**Flush caches** — stale entries amplify latency under load")
            steps.append("**Inspect downstream dependencies** — check DB slow query log and external API p99")
        if err_sum > ERROR_THRESHOLD:
            steps.append("**Check recent deployments** — if a deploy preceded the errors, roll it back")
            steps.append("**Tail error logs** — find the repeating stack trace to pinpoint root cause")
        steps.append("**Enable circuit breaker** — stop cascading failures to dependent services")
        steps.append("**Notify stakeholders** — update your incident channel with current status and ETA")

        return (
            "**Remediation steps — execute in order:**\n\n"
            + "\n".join(f"{i+1}. {s}" for i, s in enumerate(steps))
        )

    # ── Predictions / What will happen ──────────────────────
    if re.search(r"\b(predict|next|future|trend|going to|will happen|what will|forecast|expect)\b", q):
        if predictions:
            return (
                "**ARIA's predictive outlook:**\n\n"
                + "\n".join(f"• {p}" for p in predictions[:3])
                + "\n\n*Based on linear regression over the last 6 data points.*"
            )
        cpu_last = float(df["cpu"].iloc[-1])
        lat_last = float(df["latency"].iloc[-1])
        return (
            f"📈 **Trends look stable** for now.\n\n"
            f"• Current CPU: **{cpu_last:.0f}%** — no breach projected\n"
            f"• Current latency: **{lat_last:.0f}ms** — within SLO\n\n"
            f"No threshold breaches predicted in the next 5 refresh cycles. Continue monitoring."
        )

    # ── Peak latency (timing) ────────────────────────────────
    if re.search(r"\b(when|peak|worst|highest|max|spike)\b", q) and "latency" in q:
        ratio = lat_max / lat_avg if lat_avg > 0 else 1.0
        return (
            f"🕐 **Latency peaked at {lat_max:.0f}ms** at `{lat_ts}`\n\n"
            f"• Threshold: {LATENCY_THRESHOLD}ms\n"
            f"• Window average: **{lat_avg:.0f}ms**\n"
            f"• Peak-to-average ratio: **{ratio:.1f}x**\n\n"
            + (f"⚠️ SLO was breached — downstream users experienced degraded service during this window."
               if lat_max > LATENCY_THRESHOLD else
               "✅ Latency remained within acceptable bounds throughout.")
        )

    # ── Peak CPU (timing) ────────────────────────────────────
    if re.search(r"\b(when|peak|worst|highest|max)\b", q) and "cpu" in q:
        return (
            f"💻 **CPU peaked at {cpu_max:.0f}%** at `{cpu_ts}`\n\n"
            f"• Threshold: {CPU_THRESHOLD}%\n"
            f"• Window average: **{cpu_avg:.1f}%**\n"
            + (f"\n🔴 Saturation at this level causes scheduling delays — directly contributes to latency spikes."
               if cpu_max > CPU_THRESHOLD else
               "\n✅ CPU remained within normal operating range.")
        )

    # ── Latency (standalone) ─────────────────────────────────
    if re.search(r"\b(latency|slow|response time|p99|p95)\b", q):
        return (
            f"📶 **Latency summary:**\n\n"
            f"• Peak: **{lat_max:.0f}ms** at `{lat_ts}`\n"
            f"• Average: **{lat_avg:.0f}ms**\n"
            f"• Threshold: {LATENCY_THRESHOLD}ms\n\n"
            + (f"⚠️ Peak was **{lat_max/LATENCY_THRESHOLD:.1f}x** the threshold — "
               f"investigate downstream dependencies and cache hit rates."
               if lat_max > LATENCY_THRESHOLD else
               "✅ Latency is within acceptable range.")
        )

    # ── CPU (standalone) ─────────────────────────────────────
    if re.search(r"\b(cpu|processor|compute|utiliz)\b", q):
        return (
            f"💻 **CPU summary:**\n\n"
            f"• Peak: **{cpu_max:.0f}%** at `{cpu_ts}`\n"
            f"• Average: **{cpu_avg:.1f}%**\n"
            f"• Threshold: {CPU_THRESHOLD}%\n\n"
            + (f"🔴 Critically high — scale horizontally or profile for runaway threads."
               if cpu_max > CPU_THRESHOLD else
               "✅ CPU is within normal operating range.")
        )

    # ── Errors ───────────────────────────────────────────────
    if re.search(r"\b(error|fail|exception|crash|5xx|4xx)\b", q):
        err_rows = int((df["error"] > ERROR_THRESHOLD).sum())
        return (
            f"❗ **Error summary:**\n\n"
            f"• Total errors: **{err_sum}**\n"
            f"• Rows breaching threshold ({ERROR_THRESHOLD}): **{err_rows}**\n\n"
            + (f"⚠️ Error rate is elevated — tail your application logs for stack traces "
               f"and cross-reference with recent deployments."
               if err_sum > ERROR_THRESHOLD else
               "✅ Error rate is within acceptable bounds.")
        )

    # ── Correlation ───────────────────────────────────────────
    if re.search(r"\b(correlat|relation|together|both|cpu and|and cpu)\b", q):
        try:
            corr = float(np.corrcoef(df["cpu"].values, df["latency"].values)[0, 1])
        except Exception:
            return "⚠️ Could not compute correlation — insufficient data points."
        strength = "Strong" if abs(corr) > 0.7 else "Moderate" if abs(corr) > 0.4 else "Weak"
        diagnosis = (
            "High CPU is **directly driving** latency — consistent with resource saturation "
            "(the host cannot schedule threads fast enough)."
            if corr > 0.7 else
            "CPU and latency are **not strongly linked** here. The latency issue is likely "
            "**external** — check network, DB, or downstream APIs."
        )
        return (
            f"📊 **CPU ↔ Latency correlation: r={corr:.2f}** ({strength})\n\n"
            f"{diagnosis}\n\n"
            f"• CPU avg: {cpu_avg:.1f}% | Latency avg: {lat_avg:.0f}ms"
        )

    # ── Generic summary ───────────────────────────────────────
    level = "CRITICAL" if n_crit > 0 else "DEGRADED" if n_warn > 0 else "NOMINAL"
    icon  = "🔴" if n_crit > 0 else "🟡" if n_warn > 0 else "🟢"
    return (
        f"{icon} **System status: {level}**\n\n"
        f"• Anomalies: {n_crit} critical, {n_warn} warning\n"
        f"• CPU peak: **{cpu_max:.0f}%** at `{cpu_ts}`\n"
        f"• Latency peak: **{lat_max:.0f}ms** at `{lat_ts}`\n"
        f"• Total errors: **{err_sum}**\n\n"
        + ("🔴 Incident is active — ask me *what's causing it* or *how to fix it*."
           if n_crit > 0 else
           "Ask me a specific question to dig deeper into any metric.")
    )

# ══════════════════════════════════════════════
# LLM (Ollama, with smart fallback)
# ══════════════════════════════════════════════
def query_llm(prompt: str) -> str | None:
    try:
        res = requests.post(
            OLLAMA_URL,
            json={"model": MODEL, "prompt": prompt, "stream": False,
                  "options": {"temperature": 0.3}},
            timeout=LLM_TIMEOUT,
        )
        res.raise_for_status()
        text = res.json().get("response", "").strip()
        return text if text else None
    except Exception:
        return None

def build_prompt(question, anomalies, predictions, context, history):
    a_text = "\n".join(f"• {a['message']}" for a in anomalies) or "None."
    p_text = "\n".join(f"⚡ {p}" for p in predictions)         or "None."
    h_text = "\n".join(
        f"  {'Engineer' if r == 'user' else 'ARIA'}: {m}"
        for r, m, _ in history[-6:]
    )
    return f"""You are ARIA, a senior SRE AI copilot. Be concise, data-driven, and confident. Use bullet points. Do not hedge.

Active anomalies:
{a_text}

Predictions:
{p_text}
{f'Timestamp context: {context}' if context else ''}

Recent conversation:
{h_text}

Engineer: {question}
ARIA:"""

# ══════════════════════════════════════════════
# NLP INTENT + ROUTING
# ══════════════════════════════════════════════
INTENT_MAP = {
    "min_latency": [r"least latency", r"lowest latency", r"min latency", r"fastest response"],
    "max_latency": [r"highest latency", r"max latency", r"worst latency", r"slowest",
                    r"peak latency", r"when.*peak.*latency", r"when was.*latency"],
    "max_cpu":     [r"highest cpu", r"max cpu", r"peak cpu", r"when.*peak.*cpu"],
    "min_cpu":     [r"lowest cpu", r"min cpu"],
}

def extract_time(q: str) -> str | None:
    m = re.search(r"\b\d{2}:\d{2}\b", q)
    return m.group(0) if m else None

def get_log_at_time(df: pd.DataFrame, ts: str) -> dict | None:
    if df is None or df.empty:
        return None
    row = df[df["timestamp"] == ts]
    return row.iloc[0].to_dict() if not row.empty else None

def get_reply(question: str, df: pd.DataFrame,
              anomalies: list, predictions: list, history: list) -> str:
    if df is None or df.empty:
        return "⚠️ No log data available. Please select a server and run Analysis."

    q_low = question.lower()

    # Instant rule-based lookups
    for intent, patterns in INTENT_MAP.items():
        if any(re.search(p, q_low) for p in patterns):
            try:
                if intent == "min_latency":
                    r = df.loc[df["latency"].idxmin()]
                    return f"🟢 Lowest latency: **{r['latency']:.0f}ms** at `{r['timestamp']}`"
                if intent == "max_latency":
                    r   = df.loc[df["latency"].idxmax()]
                    avg = float(df["latency"].mean())
                    return (
                        f"🕐 Peak latency: **{r['latency']:.0f}ms** at `{r['timestamp']}`\n\n"
                        f"Window average: **{avg:.0f}ms** — peak was **{r['latency']/avg:.1f}x** the average."
                    )
                if intent == "max_cpu":
                    r = df.loc[df["cpu"].idxmax()]
                    return (
                        f"💻 Peak CPU: **{r['cpu']:.0f}%** at `{r['timestamp']}`\n\n"
                        f"Window average: **{df['cpu'].mean():.1f}%**"
                    )
                if intent == "min_cpu":
                    r = df.loc[df["cpu"].idxmin()]
                    return f"🟢 Lowest CPU: **{r['cpu']:.0f}%** at `{r['timestamp']}`"
            except Exception:
                break  # fall through

    # Timestamp context injection
    context  = ""
    time_ref = extract_time(question)
    if time_ref:
        log = get_log_at_time(df, time_ref)
        context = (
            f"At {time_ref}: CPU={log['cpu']}%, Mem={log.get('memory','N/A')}, "
            f"Req={log['requests']}, Err={log['error']}, "
            f"Latency={log['latency']}ms, Deploy={log.get('deployment','N/A')}"
        ) if log else f"No log entry found at {time_ref}."

    # LLM first, local fallback always works
    prompt    = build_prompt(question, anomalies, predictions, context, history)
    llm_reply = query_llm(prompt)
    if llm_reply:
        return llm_reply

    return smart_fallback(question, df, anomalies, predictions)

# ══════════════════════════════════════════════
# SEND MESSAGE (unified: text / voice / pills)
# ══════════════════════════════════════════════
def send_message(text: str, df: pd.DataFrame):
    ts = datetime.now().strftime("%H:%M:%S")
    st.session_state.chat.append(("user", text, ts))

    reply = get_reply(
        text, df,
        st.session_state.anomalies,
        st.session_state.predictions,
        st.session_state.chat,
    )
    st.session_state.chat.append(("ai", reply, datetime.now().strftime("%H:%M:%S")))

    try:
        audio_path = speak(reply)
        st.session_state["last_audio"] = audio_path
    except Exception:
        st.session_state.pop("last_audio", None)

# ══════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════
with st.sidebar:
    st.markdown("### 🛰 INCIDENT COPILOT")

    server = st.selectbox("Server", df_all["server"].unique(), label_visibility="collapsed")

    # Rebuild df only when server changes — prevents accumulating simulated rows on every rerun
    if st.session_state.get("server") != server:
        st.session_state["server"]      = server
        st.session_state["df"]          = simulate_row(df_all[df_all["server"] == server].copy())
        st.session_state["incident_id"] = f"INC-{random.randint(1000, 9999)}"
        st.session_state["analyzed"]    = False
        st.session_state["anomalies"]   = []
        st.session_state["predictions"] = []
        st.session_state["chat"]        = []
        st.session_state.pop("last_audio", None)

    # Always use the stable session-state copy
    df          = safe_df()
    incident_id = st.session_state["incident_id"] or "INC-0000"

    st.caption(f"`{incident_id}` · {server} · {len(df) if not df.empty else 0} rows")
    st.divider()

    if st.button("⬤  ANALYZE", use_container_width=True, type="primary"):
        new_df = simulate_row(df)
        st.session_state["df"]          = new_df
        st.session_state["anomalies"]   = analyze_logs(new_df)
        st.session_state["predictions"] = predict_alerts(new_df)
        st.session_state["analyzed"]    = True
        st.session_state["chat"]        = []
        st.session_state.pop("last_audio", None)
        df = new_df  # update local reference

    n = len(st.session_state.anomalies)
    p = len(st.session_state.predictions)
    if st.session_state.analyzed:
        if n > 3:   st.error(f"🔴 {n} anomalies · {p} predictions")
        elif n > 0: st.warning(f"🟡 {n} anomaly/s · {p} predictions")
        else:       st.success("🟢 Nominal")

    st.divider()
    if not df.empty:
        cpu_now = float(df["cpu"].iloc[-1])
        lat_now = float(df["latency"].iloc[-1])
        err_now = float(df["error"].iloc[-1])
        st.markdown(
            f"**Live Telemetry**\n\n"
            f"{'🔴' if cpu_now > CPU_THRESHOLD else '🟡' if cpu_now > CPU_WARN_THRESHOLD else '🟢'} "
            f"CPU `{cpu_now:.0f}%`\n\n"
            f"{'🔴' if lat_now > LATENCY_THRESHOLD else '🟡' if lat_now > LATENCY_WARN_THRESHOLD else '🟢'} "
            f"Latency `{lat_now:.0f}ms`\n\n"
            f"{'🔴' if err_now > ERROR_THRESHOLD else '🟢'} Errors `{int(err_now)}`"
        )
    st.divider()

    st.session_state.auto_speak = st.toggle("🔊 Auto-speak replies", value=st.session_state.auto_speak)

    st.divider()
    st.subheader("⚡ Actions")
    action = st.selectbox("", ["Rollback", "Scale Up", "Scale Down", "Restart", "Flush Cache"])
    if st.button("Execute", use_container_width=True):
        with st.spinner(f"{action}…"):
            time.sleep(1)
        st.success(f"✅ {action} done on {server}")

# ══════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════
st.markdown("""
<div class='copilot-header'>🛰 AI Incident Copilot</div>
<div class='copilot-sub'>Real-time monitoring &nbsp;·&nbsp; Predictive alerts &nbsp;·&nbsp; ARIA AI triage</div>
""", unsafe_allow_html=True)

# Metric cards
if not df.empty:
    cpu_peak  = float(df["cpu"].max())
    lat_peak  = float(df["latency"].max())
    err_total = int(df["error"].sum())
    req_total = int(df["requests"].sum())
    cpu_cls   = "crit" if cpu_peak > CPU_THRESHOLD else ("warn" if cpu_peak > CPU_WARN_THRESHOLD else "ok")
    lat_cls   = "crit" if lat_peak > LATENCY_THRESHOLD else ("warn" if lat_peak > LATENCY_WARN_THRESHOLD else "ok")
    err_cls   = "crit" if err_total > 5 else ("warn" if err_total > 0 else "ok")
    st.markdown(f"""
<div class='metric-grid'>
  <div class='metric-card {cpu_cls}'>
    <div class='metric-label'>CPU Peak</div>
    <div class='metric-value'>{cpu_peak:.0f}%</div>
    <div class='metric-delta'>threshold {CPU_THRESHOLD}%</div>
  </div>
  <div class='metric-card {lat_cls}'>
    <div class='metric-label'>Max Latency</div>
    <div class='metric-value'>{lat_peak:.0f}<span style='font-size:1rem'>ms</span></div>
    <div class='metric-delta'>threshold {LATENCY_THRESHOLD}ms</div>
  </div>
  <div class='metric-card {err_cls}'>
    <div class='metric-label'>Total Errors</div>
    <div class='metric-value'>{err_total}</div>
    <div class='metric-delta'>across all rows</div>
  </div>
  <div class='metric-card info'>
    <div class='metric-label'>Requests</div>
    <div class='metric-value'>{req_total:,}</div>
    <div class='metric-delta'>{server}</div>
  </div>
</div>
""", unsafe_allow_html=True)

# Status banner
n = len(st.session_state.anomalies)
if not st.session_state.analyzed:
    st.markdown("<div class='status-banner status-ok'>⬤ &nbsp; Run analysis to begin triage</div>", unsafe_allow_html=True)
elif n > 3:
    st.markdown(f"<div class='status-banner status-critical'>⬤ &nbsp; CRITICAL — {n} anomalies active</div>", unsafe_allow_html=True)
elif n > 0:
    st.markdown(f"<div class='status-banner status-warning'>⬤ &nbsp; DEGRADED — {n} anomaly/s detected</div>", unsafe_allow_html=True)
else:
    st.markdown("<div class='status-banner status-ok'>⬤ &nbsp; ALL SYSTEMS NOMINAL</div>", unsafe_allow_html=True)

# Tabs
tab_overview, tab_predict, tab_chat, tab_export = st.tabs(
    ["📊 Overview", "⚡ Predictions", "💬 ARIA Chat", "📄 Export"])

# ── OVERVIEW ─────────────────────────────────────────
with tab_overview:
    c1, c2 = st.columns([3, 2])
    with c1:
        st.markdown("<div class='section-head'>Live Metrics</div>", unsafe_allow_html=True)
        if not df.empty:
            st.line_chart(df.set_index("timestamp")[["cpu", "latency"]], height=220)
            st.markdown("<div class='section-head'>Error Rate</div>", unsafe_allow_html=True)
            st.bar_chart(df.set_index("timestamp")["error"], height=120)
    with c2:
        st.markdown("<div class='section-head'>Anomalies</div>", unsafe_allow_html=True)
        if not st.session_state.analyzed:
            st.caption("Run analysis first.")
        elif not st.session_state.anomalies:
            st.markdown("<div class='anomaly-item anomaly-warn'>No anomalies detected.</div>", unsafe_allow_html=True)
        else:
            for a in st.session_state.anomalies:
                css  = "anomaly-crit" if a["severity"] == "critical" else "anomaly-warn"
                icon = "🔴" if a["severity"] == "critical" else "🟡"
                st.markdown(f"<div class='anomaly-item {css}'>{icon} {a['message']}</div>", unsafe_allow_html=True)

        st.markdown("<div class='section-head'>Log Table</div>", unsafe_allow_html=True)
        def _hl(row):
            if row.get("cpu", 0)     > CPU_THRESHOLD:     return ["background-color:#2d1515"] * len(row)
            if row.get("latency", 0) > LATENCY_THRESHOLD: return ["background-color:#2a2010"] * len(row)
            return [""] * len(row)
        if not df.empty:
            st.dataframe(df.style.apply(_hl, axis=1), use_container_width=True, height=220)

# ── PREDICTIONS ───────────────────────────────────────
with tab_predict:
    if not st.session_state.analyzed:
        st.info("Run analysis to generate predictive alerts.")
    else:
        st.markdown("<div class='section-head'>Predictive Alerts</div>", unsafe_allow_html=True)
        if not st.session_state.predictions:
            st.markdown("<div class='status-banner status-ok'>⬤ &nbsp; No impending issues detected</div>", unsafe_allow_html=True)
        else:
            for pred in st.session_state.predictions:
                conf = "high" if "high confidence" in pred else ("moderate" if "moderate" in pred else "watch")
                pct  = {"high": 85, "moderate": 60, "watch": 40}.get(conf, 50)
                icon = {"high": "🔴", "moderate": "🟡", "watch": "🔵"}.get(conf, "⚪")
                st.markdown(f"""<div class='predict-box'>
                  <div class='predict-title'>{icon} {conf.upper()} CONFIDENCE</div>
                  {pred}
                  <div class='conf-bar-bg'><div class='conf-bar-fill' style='width:{pct}%'></div></div>
                </div>""", unsafe_allow_html=True)
        st.divider()
        if not df.empty:
            c1, c2 = st.columns(2)
            with c1:
                st.caption("CPU trend")
                st.line_chart(df["cpu"].reset_index(drop=True), height=160)
            with c2:
                st.caption("Latency trend")
                st.line_chart(df["latency"].reset_index(drop=True), height=160)

# ── ARIA CHAT ─────────────────────────────────────────
with tab_chat:
    if not st.session_state.analyzed:
        st.info("Run analysis first to activate ARIA.")
    else:
        st.markdown("<div class='section-head'>Quick Questions</div>", unsafe_allow_html=True)
        QUICK_QS = [
            "What's causing the incident?",
            "When was peak latency?",
            "What will happen next?",
            "How do I fix this?",
            "Is this critical?",
            "Correlate CPU and errors",
        ]
        cols = st.columns(3)
        for i, q in enumerate(QUICK_QS):
            if cols[i % 3].button(q, key=f"qq_{i}"):
                # Use safe_df() — never `or df` with a DataFrame object
                send_message(q, safe_df(df))
                st.rerun()

        st.markdown("<div class='section-head'>Conversation</div>", unsafe_allow_html=True)

        # Build chat HTML — render \n as <br> so bullet points display correctly
        chat_html = ""
        for role, msg, ts in st.session_state.chat:
            msg_html = msg.replace("\n", "<br>")
            if role == "user":
                chat_html += f"""
                <div class='msg-row-user'>
                  <div class='bubble-user'>
                    <div class='bubble-meta'><span class='badge-you'>YOU</span> · {ts}</div>
                    {msg_html}
                  </div>
                </div>"""
            else:
                chat_html += f"""
                <div class='msg-row-ai'>
                  <div class='bubble-ai'>
                    <div class='bubble-meta'><span class='badge-aria'>ARIA</span> · {ts}</div>
                    {msg_html}
                  </div>
                </div>"""

        if not st.session_state.chat:
            chat_html = "<div style='color:var(--muted);font-size:0.8rem;text-align:center;padding:40px 0'>Ask ARIA a question below or pick a quick question above.</div>"

        st.markdown(f"<div class='chat-outer'>{chat_html}</div>", unsafe_allow_html=True)

        # Audio player
        if "last_audio" in st.session_state and st.session_state.chat:
            if st.session_state.chat[-1][0] == "ai":
                st.markdown("**🔊 ARIA's voice reply:**")
                st.audio(st.session_state["last_audio"], autoplay=st.session_state.auto_speak)

        # Action row
        col_replay, col_clear, _ = st.columns([1, 1, 5])
        with col_replay:
            if st.session_state.chat and st.button("🔊 Replay"):
                last_ai = next((m for r, m, _ in reversed(st.session_state.chat) if r == "ai"), None)
                if last_ai:
                    try:
                        st.audio(speak(last_ai))
                    except Exception:
                        st.warning("Could not generate audio.")
        with col_clear:
            if st.session_state.chat and st.button("🗑️ Clear"):
                st.session_state.chat = []
                st.session_state.pop("last_audio", None)
                st.rerun()

        # Voice input
        with st.expander("🎤 Voice Input"):
            audio = st.audio_input("Record your question")
            if audio:
                st.audio(audio)
                with st.spinner("Transcribing…"):
                    try:
                        transcript = transcribe(audio)
                        st.success(f"📝 Heard: *{transcript}*")
                        if st.button("Send voice →", key="send_voice"):
                            send_message(transcript, safe_df(df))
                            st.rerun()
                    except Exception as e:
                        st.error(f"Transcription failed: {e}")

        # Text input
        user_input = st.chat_input("Ask ARIA anything about this incident…")
        if user_input:
            send_message(user_input, safe_df(df))
            st.rerun()

# ── EXPORT ────────────────────────────────────────────
with tab_export:
    st.subheader("Export Incident Report")
    report = {
        "incident_id":   incident_id,
        "server":        server,
        "generated_at":  datetime.now().isoformat(),
        "anomaly_count": len(st.session_state.anomalies),
        "anomalies":     [a["message"] for a in st.session_state.anomalies],
        "predictions":   st.session_state.predictions,
        "chat_history":  [
            {"role": r, "message": m, "timestamp": ts}
            for r, m, ts in st.session_state.chat
        ],
    }
    st.json(report)
    st.download_button(
        "⬇️ Download JSON",
        json.dumps(report, indent=2),
        f"{incident_id}_report.json",
        "application/json",
    )