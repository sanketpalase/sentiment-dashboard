import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime, timedelta
import time
from collections import Counter
import re

from fetchers import fetch_reddit, fetch_moneycontrol, fetch_twitter_mock
from sentiment import analyze_sentiment, analyze_batch, get_sentiment_label, get_emoji, get_active_engine

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Sentiment Pulse",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300;400;600;700&family=JetBrains+Mono:wght@400;600&display=swap');

html, body, [class*="css"] {
    font-family: 'Space Grotesk', sans-serif;
}

.stApp {
    background: #0a0e1a;
    color: #e2e8f0;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: #0f1629 !important;
    border-right: 1px solid #1e2a45;
}

/* Metric cards */
.metric-card {
    background: linear-gradient(135deg, #0f1629 0%, #1a2240 100%);
    border: 1px solid #1e2a45;
    border-radius: 16px;
    padding: 20px 24px;
    margin-bottom: 12px;
    transition: border-color 0.2s;
}
.metric-card:hover { border-color: #3b82f6; }
.metric-title {
    font-size: 12px;
    font-weight: 600;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: #64748b;
    margin-bottom: 8px;
}
.metric-value {
    font-size: 36px;
    font-weight: 700;
    font-family: 'JetBrains Mono', monospace;
    line-height: 1.1;
}
.positive { color: #22d3ee; }
.negative { color: #f87171; }
.neutral  { color: #94a3b8; }

/* Post cards */
.post-card {
    background: #0f1629;
    border: 1px solid #1e2a45;
    border-left: 4px solid;
    border-radius: 12px;
    padding: 14px 18px;
    margin-bottom: 10px;
    font-size: 14px;
    line-height: 1.6;
}
.post-card.pos { border-left-color: #22d3ee; }
.post-card.neg { border-left-color: #f87171; }
.post-card.neu { border-left-color: #475569; }

.post-meta {
    font-size: 11px;
    color: #475569;
    margin-top: 8px;
    font-family: 'JetBrains Mono', monospace;
}

/* Source badge */
.badge {
    display: inline-block;
    padding: 2px 8px;
    border-radius: 4px;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 0.06em;
    text-transform: uppercase;
}
.badge-reddit    { background: #ff4500; color: white; }
.badge-twitter   { background: #1d9bf0; color: white; }
.badge-moneyctrl { background: #e8a000; color: #0a0e1a; }

/* Section headers */
.section-header {
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.15em;
    text-transform: uppercase;
    color: #3b82f6;
    padding: 8px 0 4px 0;
    border-bottom: 1px solid #1e2a45;
    margin-bottom: 16px;
}

/* Live indicator */
.live-dot {
    display: inline-block;
    width: 8px; height: 8px;
    background: #22c55e;
    border-radius: 50%;
    margin-right: 6px;
    animation: pulse 1.5s infinite;
}
@keyframes pulse {
    0%,100% { opacity:1; }
    50%      { opacity:0.3; }
}

/* Scrollable feed */
.feed-scroll {
    max-height: 520px;
    overflow-y: auto;
    padding-right: 4px;
}
</style>
""", unsafe_allow_html=True)

# ── Session state ──────────────────────────────────────────────────────────────
if "all_posts" not in st.session_state:
    st.session_state.all_posts = []
if "last_refresh" not in st.session_state:
    st.session_state.last_refresh = datetime.now()

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 📡 Sentiment Pulse")
    st.markdown("---")

    st.markdown("### 🔍 Topic")
    query = st.text_input("Search keyword / stock", value="Nifty 50", label_visibility="collapsed")

    st.markdown("### 📦 Sources")
    use_reddit     = st.checkbox("Reddit",       value=True)
    use_twitter    = st.checkbox("Twitter / X (mock)", value=True)
    use_moneyctrl  = st.checkbox("MoneyControl", value=True)

    st.markdown("### ⚙️ Settings")
    auto_refresh   = st.checkbox("Auto-refresh", value=False)
    refresh_secs   = st.slider("Refresh interval (s)", 15, 120, 30, disabled=not auto_refresh)
    post_limit     = st.slider("Posts per source", 5, 25, 10)

    st.markdown("---")
    refresh_btn = st.button("🔄 Refresh Now", use_container_width=True)

    st.markdown("### 🔑 API Keys")
    with st.expander("Configure (optional)"):
        st.text_input("Reddit Client ID",     type="password", key="reddit_id")
        st.text_input("Reddit Client Secret", type="password", key="reddit_secret")
        st.text_input("Twitter Bearer Token", type="password", key="twitter_token")
        st.caption("Leave blank to use demo/mock data")

# ── Fetch data ─────────────────────────────────────────────────────────────────
def load_data():
    posts = []
    with st.spinner("Fetching latest posts…"):
        if use_reddit:
            posts += fetch_reddit(
                query, limit=post_limit,
                client_id=st.session_state.get("reddit_id", ""),
                client_secret=st.session_state.get("reddit_secret", ""),
            )
        if use_twitter:
            posts += fetch_twitter_mock(query, limit=post_limit)
        if use_moneyctrl:
            posts += fetch_moneycontrol(query, limit=post_limit)

    # Run FinBERT batch inference (falls back to VADER if not installed)
    if posts:
        texts  = [p["text"] for p in posts]
        scores = analyze_batch(texts)
        for p, s in zip(posts, scores):
            p.update(s)

    st.session_state.all_posts = posts
    st.session_state.last_refresh = datetime.now()

# Auto-refresh logic
if auto_refresh:
    elapsed = (datetime.now() - st.session_state.last_refresh).seconds
    if elapsed >= refresh_secs:
        load_data()

if refresh_btn or not st.session_state.all_posts:
    load_data()

# ── Main layout ────────────────────────────────────────────────────────────────
posts = st.session_state.all_posts
df = pd.DataFrame(posts) if posts else pd.DataFrame()

# Header
col_title, col_live = st.columns([4, 1])
with col_title:
    st.markdown(f"## 🧠 Sentiment Dashboard — *{query}*")
with col_live:
    st.markdown(
        f'<div style="text-align:right; padding-top:14px; color:#64748b; font-size:12px;">'
        f'<span class="live-dot"></span>'
        f'<span style="background:#1e2a45; border:1px solid #3b82f6; border-radius:4px; '
        f'padding:2px 8px; font-size:10px; font-weight:700; color:#3b82f6; letter-spacing:.08em;">'
        f'⚡ {get_active_engine()}</span>&nbsp;&nbsp;'
        f'Updated {st.session_state.last_refresh.strftime("%H:%M:%S")}</div>',
        unsafe_allow_html=True
    )

st.markdown("---")

if df.empty:
    st.warning("No data fetched. Try refreshing or check your API keys.")
    st.stop()

# ── KPI row ────────────────────────────────────────────────────────────────────
total  = len(df)
pos_pct = round(len(df[df["label"] == "positive"]) / total * 100)
neg_pct = round(len(df[df["label"] == "negative"]) / total * 100)
neu_pct = 100 - pos_pct - neg_pct
avg_compound = round(df["compound"].mean(), 3)

k1, k2, k3, k4, k5 = st.columns(5)
kpi_data = [
    (k1, "Total Posts",     str(total),      "neutral"),
    (k2, "Positive",        f"{pos_pct}%",   "positive"),
    (k3, "Negative",        f"{neg_pct}%",   "negative"),
    (k4, "Neutral",         f"{neu_pct}%",   "neutral"),
    (k5, "Avg Compound",    str(avg_compound),"positive" if avg_compound >= 0 else "negative"),
]
for col, title, val, cls in kpi_data:
    with col:
        st.markdown(
            f'<div class="metric-card">'
            f'<div class="metric-title">{title}</div>'
            f'<div class="metric-value {cls}">{val}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

st.markdown("<br>", unsafe_allow_html=True)

# ── Charts row ─────────────────────────────────────────────────────────────────
ch1, ch2, ch3 = st.columns([1.2, 1.5, 1.3])

# Donut chart
with ch1:
    st.markdown('<div class="section-header">Sentiment Split</div>', unsafe_allow_html=True)
    donut_df = df["label"].value_counts().reset_index()
    donut_df.columns = ["label", "count"]
    color_map = {"positive": "#22d3ee", "negative": "#f87171", "neutral": "#475569"}
    fig_donut = px.pie(
        donut_df, names="label", values="count",
        hole=0.62,
        color="label",
        color_discrete_map=color_map,
    )
    fig_donut.update_traces(textinfo="percent", textfont_size=13)
    fig_donut.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_color="#94a3b8",
        legend=dict(orientation="h", yanchor="bottom", y=-0.25, font_size=12),
        margin=dict(t=10, b=10, l=10, r=10),
        height=260,
    )
    st.plotly_chart(fig_donut, use_container_width=True)

# Source breakdown stacked bar
with ch2:
    st.markdown('<div class="section-header">By Source</div>', unsafe_allow_html=True)
    if "source" in df.columns:
        src_df = df.groupby(["source", "label"]).size().reset_index(name="count")
        fig_bar = px.bar(
            src_df, x="source", y="count", color="label",
            color_discrete_map=color_map,
            barmode="stack",
        )
        fig_bar.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font_color="#94a3b8",
            xaxis=dict(title="", gridcolor="#1e2a45"),
            yaxis=dict(title="", gridcolor="#1e2a45", gridwidth=0.5),
            legend=dict(orientation="h", yanchor="bottom", y=-0.35, font_size=11),
            margin=dict(t=10, b=10, l=0, r=0),
            height=260,
        )
        st.plotly_chart(fig_bar, use_container_width=True)

# Compound score distribution
with ch3:
    st.markdown('<div class="section-header">Score Distribution</div>', unsafe_allow_html=True)
    fig_hist = px.histogram(
        df, x="compound", nbins=20,
        color_discrete_sequence=["#3b82f6"],
    )
    fig_hist.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_color="#94a3b8",
        xaxis=dict(title="Compound Score", gridcolor="#1e2a45"),
        yaxis=dict(title="", gridcolor="#1e2a45"),
        margin=dict(t=10, b=10, l=0, r=0),
        height=260,
        bargap=0.05,
    )
    fig_hist.add_vline(x=0, line_dash="dash", line_color="#475569")
    st.plotly_chart(fig_hist, use_container_width=True)

# ── Trend line (compound over time) ───────────────────────────────────────────
if "timestamp" in df.columns and df["timestamp"].notna().any():
    st.markdown('<div class="section-header">Sentiment Over Time</div>', unsafe_allow_html=True)
    df_sorted = df.sort_values("timestamp")
    fig_line = px.line(
        df_sorted, x="timestamp", y="compound",
        color="source" if "source" in df.columns else None,
        color_discrete_sequence=["#22d3ee", "#f87171", "#e8a000"],
    )
    fig_line.add_hline(y=0, line_dash="dot", line_color="#475569")
    fig_line.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_color="#94a3b8",
        xaxis=dict(title="", gridcolor="#1e2a45"),
        yaxis=dict(title="Compound Score", gridcolor="#1e2a45"),
        legend=dict(orientation="h", yanchor="bottom", y=-0.25),
        height=220,
        margin=dict(t=10, b=10, l=0, r=0),
    )
    st.plotly_chart(fig_line, use_container_width=True)

# ── Top keywords ───────────────────────────────────────────────────────────────
st.markdown('<div class="section-header">Top Keywords</div>', unsafe_allow_html=True)
all_text = " ".join(df["text"].tolist()).lower()
stopwords = {"the","a","an","is","in","on","at","to","of","for","and","or","but","not",
             "this","that","it","with","are","was","be","been","has","have","had",
             "will","would","can","could","should","may","might","do","did","i",
             "you","he","she","we","they","my","your","his","her","our","their",
             "s","t","re","ll","ve","d","m"}
words = [w for w in re.findall(r'\b[a-z]{3,}\b', all_text) if w not in stopwords]
top_words = Counter(words).most_common(20)

if top_words:
    wdf = pd.DataFrame(top_words, columns=["word", "count"])
    fig_kw = px.bar(
        wdf, x="count", y="word", orientation="h",
        color="count",
        color_continuous_scale=[[0,"#1e2a45"],[0.5,"#3b82f6"],[1,"#22d3ee"]],
    )
    fig_kw.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_color="#94a3b8",
        yaxis=dict(categoryorder="total ascending", title=""),
        xaxis=dict(title="mentions", gridcolor="#1e2a45"),
        coloraxis_showscale=False,
        height=340,
        margin=dict(t=10, b=10, l=0, r=0),
    )
    st.plotly_chart(fig_kw, use_container_width=True)

# ── Live feed ──────────────────────────────────────────────────────────────────
st.markdown('<div class="section-header">Live Feed</div>', unsafe_allow_html=True)

tab_all, tab_pos, tab_neg = st.tabs(["All", "🟢 Positive", "🔴 Negative"])

def render_posts(subset):
    for _, row in subset.iterrows():
        label = row.get("label", "neutral")
        css_class = {"positive": "pos", "negative": "neg", "neutral": "neu"}.get(label, "neu")
        source = row.get("source", "unknown")
        badge_cls = {"Reddit": "badge-reddit", "Twitter": "badge-twitter",
                     "MoneyControl": "badge-moneyctrl"}.get(source, "badge-reddit")
        ts = row.get("timestamp", "")
        ts_str = ts.strftime("%d %b %H:%M") if hasattr(ts, "strftime") else str(ts)[:16]
        compound = row.get("compound", 0)
        emoji = get_emoji(label)

        st.markdown(
            f'<div class="post-card {css_class}">'
            f'<span class="badge {badge_cls}">{source}</span>&nbsp;'
            f'<span style="color:#64748b; font-size:11px;">{ts_str}</span>'
            f'<p style="margin:8px 0 4px 0;">{row["text"][:280]}</p>'
            f'<div class="post-meta">'
            f'{emoji} {label.upper()} &nbsp;|&nbsp; '
            f'compound: <span style="font-family:monospace; color:#3b82f6;">{compound:+.3f}</span>'
            f'</div></div>',
            unsafe_allow_html=True,
        )

with tab_all:
    render_posts(df.head(40))
with tab_pos:
    pos_df = df[df["label"] == "positive"]
    if pos_df.empty:
        st.info("No positive posts found.")
    else:
        render_posts(pos_df.head(20))
with tab_neg:
    neg_df = df[df["label"] == "negative"]
    if neg_df.empty:
        st.info("No negative posts found.")
    else:
        render_posts(neg_df.head(20))

# ── Auto-refresh countdown ─────────────────────────────────────────────────────
if auto_refresh:
    elapsed = (datetime.now() - st.session_state.last_refresh).seconds
    remaining = max(0, refresh_secs - elapsed)
    st.markdown(
        f'<p style="text-align:center; color:#475569; font-size:12px;">'
        f'Auto-refreshing in <b style="color:#3b82f6;">{remaining}s</b></p>',
        unsafe_allow_html=True
    )
    time.sleep(1)
    st.rerun()
