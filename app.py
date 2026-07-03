"""
app.py — Customer Feedback Sentiment Dashboard
Run with: streamlit run app.py
"""

import io
import warnings
import nltk
import pandas as pd
import streamlit as st
from wordcloud import WordCloud
import matplotlib.pyplot as plt

# Suppress warnings
warnings.filterwarnings("ignore")

# Download TextBlob / NLTK corpora on first run
nltk.download("punkt", quiet=True)
nltk.download("averaged_perceptron_tagger", quiet=True)
nltk.download("punkt_tab", quiet=True)
nltk.download("averaged_perceptron_tagger_eng", quiet=True)

from sentiment_engine import analyze_sentiment, enrich_dataframe, get_summary_stats
import charts


# ── Page config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Feedback Pulse",
    page_icon="💬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Global CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

html, body, [class*="css"] { font-family: 'Inter', system-ui, sans-serif; }

/* Dark slate background */
.stApp { background-color: #0f172a; }

/* Sidebar */
section[data-testid="stSidebar"] {
    background-color: #1e293b;
    border-right: 1px solid #334155;
}

/* Metric cards */
.metric-card {
    background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
    border: 1px solid #334155;
    border-radius: 12px;
    padding: 20px 24px;
    text-align: center;
    transition: border-color 0.2s;
}
.metric-card:hover { border-color: #6366f1; }
.metric-value { font-size: 2.2rem; font-weight: 700; color: #e2e8f0; line-height: 1.1; }
.metric-label { font-size: 0.78rem; color: #94a3b8; letter-spacing: 0.06em; text-transform: uppercase; margin-top: 4px; }
.metric-sub { font-size: 0.85rem; color: #64748b; margin-top: 2px; }

/* Section headers */
.section-header {
    font-size: 1rem;
    font-weight: 600;
    color: #94a3b8;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    margin: 28px 0 12px;
    padding-bottom: 6px;
    border-bottom: 1px solid #334155;
}

/* Feedback pill */
.sentiment-pill {
    display: inline-block;
    padding: 2px 10px;
    border-radius: 999px;
    font-size: 0.75rem;
    font-weight: 600;
}

/* Chart containers */
.chart-card {
    background: #1e293b;
    border: 1px solid #334155;
    border-radius: 12px;
    padding: 16px;
}

/* Streamlit overrides */
div[data-testid="stMetric"] { display: none; }
.stDataFrame { border-radius: 8px; overflow: hidden; }
h1, h2, h3 { color: #e2e8f0 !important; }
p, li { color: #cbd5e1; }
.stTextInput > div > div > input { background: #1e293b; color: #e2e8f0; border: 1px solid #334155; }
.stSelectbox > div > div { background: #1e293b; color: #e2e8f0; }
</style>
""", unsafe_allow_html=True)


# ── Data loading ─────────────────────────────────────────────────────────────
@st.cache_data(show_spinner="Analysing feedback sentiment…")
def load_data(file_bytes: bytes | None, filepath: str = "data/feedback.csv") -> pd.DataFrame:
    if file_bytes is not None:
        df = pd.read_csv(io.BytesIO(file_bytes))
    else:
        df = pd.read_csv(filepath)
    df = enrich_dataframe(df, text_col="feedback")
    df["date"] = pd.to_datetime(df["date"])
    return df


# ── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 💬 Feedback Pulse")
    st.markdown("*Sentiment analysis dashboard*")
    st.divider()

    uploaded = st.file_uploader("Upload your CSV", type=["csv"], help="Must include: feedback, rating, category, date columns")

    st.markdown("#### Filters")

    if uploaded:
        raw_df = load_data(uploaded.read())
    else:
        raw_df = load_data(None)

    categories = ["All"] + sorted(raw_df["category"].unique().tolist())
    selected_cat = st.selectbox("Category", categories)

    sentiments = ["All", "Positive", "Neutral", "Negative"]
    selected_sent = st.selectbox("Sentiment", sentiments)

    min_rating, max_rating = int(raw_df["rating"].min()), int(raw_df["rating"].max())
    rating_range = st.slider("Rating range", min_rating, max_rating, (min_rating, max_rating))

    date_min = raw_df["date"].min().date()
    date_max = raw_df["date"].max().date()
    date_range = st.date_input("Date range", value=(date_min, date_max), min_value=date_min, max_value=date_max)

    st.divider()
    st.markdown("#### Live Analyser")
    live_text = st.text_area("Paste any text", placeholder="Type feedback to analyse…", height=100)
    if live_text.strip():
        result = analyze_sentiment(live_text)
        st.markdown(f"""
        <div style="background:#0f172a;border:1px solid #334155;border-radius:8px;padding:12px;margin-top:8px;">
        <div style="font-size:1.8rem;text-align:center;">{result['emoji']}</div>
        <div style="text-align:center;font-weight:700;color:{result['color']};margin:4px 0;">{result['label']}</div>
        <div style="color:#94a3b8;font-size:0.8rem;">Polarity: <b style="color:#e2e8f0;">{result['polarity']}</b></div>
        <div style="color:#94a3b8;font-size:0.8rem;">Subjectivity: <b style="color:#e2e8f0;">{result['subjectivity']}</b></div>
        </div>""", unsafe_allow_html=True)


# ── Apply filters ─────────────────────────────────────────────────────────────
df = raw_df.copy()
if selected_cat != "All":
    df = df[df["category"] == selected_cat]
if selected_sent != "All":
    df = df[df["label"] == selected_sent]
df = df[(df["rating"] >= rating_range[0]) & (df["rating"] <= rating_range[1])]
if len(date_range) == 2:
    df = df[(df["date"].dt.date >= date_range[0]) & (df["date"].dt.date <= date_range[1])]

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("# 💬 Customer Feedback Pulse")
st.markdown(f"Showing **{len(df)}** of **{len(raw_df)}** feedback entries after filters")

if df.empty:
    st.warning("No data matches the selected filters. Adjust the sidebar filters.")
    st.stop()

stats = get_summary_stats(df)

# ── KPI Cards ─────────────────────────────────────────────────────────────────
st.markdown('<div class="section-header">Key Metrics</div>', unsafe_allow_html=True)
c1, c2, c3, c4, c5 = st.columns(5)

cards = [
    (c1, stats["total"], "Total Reviews", ""),
    (c2, f"{stats['positive_pct']}%", "Positive Sentiment", f"{stats['positive']} reviews"),
    (c3, f"{stats['negative_pct']}%", "Negative Sentiment", f"{stats['negative']} reviews"),
    (c4, f"{stats['avg_rating']} ★", "Avg Star Rating", "out of 5"),
    (c5, f"{stats['avg_polarity']:+.3f}", "Avg Polarity", "−1 negative → +1 positive"),
]

for col, value, label, sub in cards:
    with col:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{value}</div>
            <div class="metric-label">{label}</div>
            <div class="metric-sub">{sub}</div>
        </div>""", unsafe_allow_html=True)

# ── Row 1: Donut + Polarity Histogram ─────────────────────────────────────────
st.markdown('<div class="section-header">Sentiment Overview</div>', unsafe_allow_html=True)
col_a, col_b, col_c = st.columns([1, 1.6, 1])

with col_a:
    st.markdown("**Sentiment Split**")
    st.plotly_chart(charts.sentiment_donut(df), use_container_width=True)

with col_b:
    st.markdown("**Polarity Score Distribution**")
    st.plotly_chart(charts.polarity_histogram(df), use_container_width=True)

with col_c:
    st.markdown("**Subjectivity Meter**")
    st.plotly_chart(charts.subjectivity_gauge(df["subjectivity"].mean()), use_container_width=True)

    # Top positive/negative quick-stats
    pos_count = (df["label"] == "Positive").sum()
    neg_count = (df["label"] == "Negative").sum()
    st.markdown(f"""
    <div style="background:#0f172a;border:1px solid #334155;border-radius:8px;padding:12px;margin-top:4px;font-size:0.85rem;">
    <div style="color:#22c55e;font-weight:600;">😊 Positive: {pos_count}</div>
    <div style="color:#f59e0b;font-weight:600;margin-top:4px;">😐 Neutral: {stats['neutral']}</div>
    <div style="color:#ef4444;font-weight:600;margin-top:4px;">😠 Negative: {neg_count}</div>
    </div>""", unsafe_allow_html=True)

# ── Row 2: Category breakdown + Trend ─────────────────────────────────────────
st.markdown('<div class="section-header">Category & Time Analysis</div>', unsafe_allow_html=True)
col_d, col_e = st.columns(2)

with col_d:
    st.markdown("**Sentiment by Category**")
    st.plotly_chart(charts.sentiment_by_category(df), use_container_width=True)

with col_e:
    st.markdown("**Sentiment Trend Over Time**")
    st.plotly_chart(charts.trend_over_time(df), use_container_width=True)

# ── Row 3: Rating bar + Scatter ───────────────────────────────────────────────
st.markdown('<div class="section-header">Rating Analysis</div>', unsafe_allow_html=True)
col_f, col_g = st.columns(2)

with col_f:
    st.markdown("**Rating Distribution**")
    st.plotly_chart(charts.rating_bar(df), use_container_width=True)

with col_g:
    st.markdown("**Polarity vs Star Rating**")
    st.plotly_chart(charts.polarity_vs_rating(df), use_container_width=True)

# ── Word Cloud ─────────────────────────────────────────────────────────────────
st.markdown('<div class="section-header">Word Cloud</div>', unsafe_allow_html=True)
wc_col1, wc_col2, wc_col3 = st.columns([1, 2, 1])

with wc_col2:
    wc_filter = st.radio("Show words from:", ["All", "Positive", "Negative", "Neutral"], horizontal=True)
    wc_df = df if wc_filter == "All" else df[df["label"] == wc_filter]

    if not wc_df.empty:
        text = " ".join(wc_df["feedback"].dropna().tolist())
        wc = WordCloud(
            width=800, height=380,
            background_color="#0f172a",
            colormap="cool" if wc_filter != "Negative" else "Reds",
            max_words=80,
            collocations=False,
        ).generate(text)
        fig_wc, ax = plt.subplots(figsize=(10, 4.5))
        ax.imshow(wc, interpolation="bilinear")
        ax.axis("off")
        fig_wc.patch.set_facecolor("#0f172a")
        ax.set_facecolor("#0f172a")
        st.pyplot(fig_wc)
    else:
        st.info("No text available for this filter.")

# ── Raw Data Table ─────────────────────────────────────────────────────────────
st.markdown('<div class="section-header">Feedback Explorer</div>', unsafe_allow_html=True)

show_cols = ["date", "customer_name", "product" if "product" in df.columns else "category",
             "category", "rating", "feedback", "label", "polarity", "subjectivity"]
show_cols = [c for c in show_cols if c in df.columns]

search = st.text_input("🔍 Search feedback text", placeholder="e.g. crash, amazing, slow…")
display_df = df[show_cols].copy()
if search.strip():
    display_df = display_df[display_df["feedback"].str.contains(search, case=False, na=False)]

# Colour-code label column
def highlight_label(val):
    colours = {"Positive": "color:#22c55e;font-weight:600",
                "Negative": "color:#ef4444;font-weight:600",
                "Neutral":  "color:#f59e0b;font-weight:600"}
    return colours.get(val, "")

st.dataframe(
    display_df.sort_values("date", ascending=False).reset_index(drop=True),
    use_container_width=True,
    height=380,
)

# ── Export ─────────────────────────────────────────────────────────────────────
st.divider()
export_csv = df[show_cols].to_csv(index=False).encode("utf-8")
st.download_button(
    label="⬇ Download Enriched CSV",
    data=export_csv,
    file_name="feedback_with_sentiment.csv",
    mime="text/csv",
)

st.caption("Built with Streamlit · TextBlob · Plotly · WordCloud")
