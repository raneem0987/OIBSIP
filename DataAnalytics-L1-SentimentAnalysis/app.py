import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)

from src.preprocessing import clean_text

# =========================================================
# 1. PAGE CONFIGURATION & PATHS
# =========================================================
st.set_page_config(
    page_title="AeroSense | Airline Intelligence",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "Tweets.csv"
MODEL_PATH = BASE_DIR / "models" / "sentiment_model.pkl"
VECTORIZER_PATH = BASE_DIR / "models" / "tfidf_vectorizer.pkl"
COMPARISON_PATH = BASE_DIR / "models" / "model_comparison.csv"

NAV_ITEMS = [
    "Executive Overview",
    "Sentiment Intelligence",
    "Customer Complaints",
    "AI Prediction Studio",
    "Model Performance",
    "Data Explorer",
]

COLORS = {
    "negative": "#E45B66",
    "neutral": "#E7A63D",
    "positive": "#24A681",
    "navy": "#15243B",
    "blue": "#4263EB",
    "muted": "#8290A5",
}

PLOT_TEMPLATE = "plotly_white"


# =========================================================
# 2. ENTERPRISE UI SYSTEM
# =========================================================
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');

    :root {
        --ink: #17243A;
        --muted: #7D8AA0;
        --line: #E7ECF3;
        --surface: #FFFFFF;
        --canvas: #F4F6FA;
        --navy: #111D30;
        --blue: #4263EB;
    }

    html, body, [class*="css"] {
        font-family: 'DM Sans', 'Segoe UI', sans-serif;
    }

    .stApp {
        background: var(--canvas);
        color: var(--ink);
    }

    [data-testid="stHeader"] {
        background: rgba(244, 246, 250, 0.88);
    }

    .block-container {
        max-width: 1580px;
        padding: 1.7rem 2.6rem 3rem;
    }

    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #101B2D 0%, #172840 100%);
        border-right: 1px solid #26364E;
    }

    [data-testid="stSidebar"] > div:first-child {
        padding: 1.5rem 1rem 2rem;
    }

    [data-testid="stSidebar"] * {
        color: #EAF0F8;
    }

    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
        color: #9EACC0;
    }

    .brand-lockup {
        display: flex;
        align-items: center;
        gap: 11px;
        padding: 5px 7px 18px;
    }

    .brand-mark {
        width: 42px;
        height: 42px;
        border-radius: 13px;
        display: grid;
        place-items: center;
        background: linear-gradient(135deg, #5B7CFA, #2946B8);
        color: white;
        font-size: 22px;
        box-shadow: 0 8px 22px rgba(55, 91, 220, .30);
    }

    .brand-name {
        font-size: 18px;
        font-weight: 800;
        letter-spacing: -.5px;
        color: #FFFFFF;
        line-height: 1.15;
    }

    .brand-sub {
        font-size: 9px;
        color: #8FA2BD;
        letter-spacing: 1.5px;
        margin-top: 4px;
        font-weight: 700;
    }

    .sidebar-label {
        color: #7185A2;
        font-size: 10px;
        font-weight: 800;
        letter-spacing: 1.5px;
        margin: 17px 8px 9px;
    }

    [data-testid="stSidebar"] [data-testid="stRadio"] > div {
        gap: 5px;
    }

    [data-testid="stSidebar"] [data-testid="stRadio"] label {
        border-radius: 10px;
        padding: 8px 11px;
        transition: background .18s ease;
        font-size: 13px;
    }

    [data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
        background: rgba(255,255,255,.08);
    }

    [data-testid="stSidebar"] [data-testid="stRadio"] label p {
        color: #DCE5F2 !important;
        font-weight: 600;
    }

    [data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) {
        background: #29416A;
        border: 1px solid #3C5D91;
    }

    .sidebar-status {
        margin-top: 26px;
        padding: 13px;
        border: 1px solid rgba(154, 180, 218, .18);
        background: rgba(255,255,255,.045);
        border-radius: 12px;
    }

    .status-dot {
        display: inline-block;
        width: 7px;
        height: 7px;
        border-radius: 50%;
        background: #35C995;
        margin-right: 7px;
        box-shadow: 0 0 0 4px rgba(53,201,149,.12);
    }

    .status-text {
        font-size: 11px;
        color: #C5D3E6;
        font-weight: 700;
    }

    .topline {
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 16px;
        margin-bottom: 22px;
        padding-bottom: 15px;
        border-bottom: 1px solid var(--line);
    }

    .eyebrow {
        color: #71809A;
        text-transform: uppercase;
        font-size: 10px;
        font-weight: 800;
        letter-spacing: 1.7px;
        margin-bottom: 7px;
    }

    .page-title {
        color: #17243A;
        font-size: 30px;
        font-weight: 800;
        letter-spacing: -1.1px;
        line-height: 1.15;
        margin: 0;
    }

    .page-description {
        color: #7D8AA0;
        font-size: 13px;
        margin-top: 8px;
    }

    .top-pill {
        display: inline-flex;
        align-items: center;
        gap: 8px;
        border: 1px solid #DCE6E2;
        background: #F2FBF7;
        color: #248765;
        padding: 8px 12px;
        border-radius: 30px;
        font-size: 11px;
        font-weight: 800;
        white-space: nowrap;
    }

    .metric-card {
        position: relative;
        background: #FFFFFF;
        border: 1px solid #E6EBF2;
        border-radius: 15px;
        padding: 19px 20px 18px;
        min-height: 132px;
        box-shadow: 0 5px 18px rgba(25, 42, 70, .035);
        overflow: hidden;
    }

    .metric-card:before {
        content: '';
        position: absolute;
        left: 0;
        top: 0;
        bottom: 0;
        width: 3px;
        background: var(--accent, #4263EB);
    }

    .metric-label {
        color: #8290A5;
        font-size: 10px;
        font-weight: 800;
        text-transform: uppercase;
        letter-spacing: 1.1px;
        margin-bottom: 14px;
    }

    .metric-value {
        color: #17243A;
        font-size: 29px;
        line-height: 1;
        font-weight: 800;
        letter-spacing: -1px;
    }

    .metric-note {
        color: #9AA5B5;
        font-size: 10px;
        margin-top: 11px;
    }

    .section-heading {
        display: flex;
        align-items: center;
        justify-content: space-between;
        margin: 27px 0 12px;
        gap: 12px;
    }

    .section-heading span:first-child {
        color: #1A2941;
        font-size: 16px;
        font-weight: 800;
        letter-spacing: -.3px;
    }

    .section-heading span:last-child {
        color: #97A2B2;
        font-size: 10px;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 1px;
    }

    .insight-card {
        background: #FFFFFF;
        border: 1px solid #E7ECF3;
        border-radius: 14px;
        padding: 17px 18px;
        min-height: 104px;
    }

    .insight-kicker {
        color: #8A97A9;
        font-size: 10px;
        font-weight: 800;
        letter-spacing: 1px;
        text-transform: uppercase;
        margin-bottom: 9px;
    }

    .insight-value {
        color: #1A2941;
        font-size: 14px;
        font-weight: 700;
        line-height: 1.5;
    }

    [data-testid="stPlotlyChart"] {
        background: #FFFFFF;
        border: 1px solid #E7ECF3;
        border-radius: 14px;
        padding: 8px 8px 2px;
        box-shadow: 0 4px 16px rgba(25,42,70,.025);
    }

    [data-testid="stDataFrame"] {
        border: 1px solid #E6EBF2;
        border-radius: 12px;
        overflow: hidden;
        background: white;
    }

    .stButton > button, .stDownloadButton > button {
        border-radius: 9px;
        font-weight: 700;
        min-height: 40px;
        border: 1px solid #DCE3ED;
    }

    .stButton > button[kind="primary"] {
        background: #3458D4;
        border-color: #3458D4;
        color: white;
    }

    .stButton > button[kind="primary"]:hover {
        background: #2849BD;
        border-color: #2849BD;
        color: white;
    }

    .stTextInput input, .stTextArea textarea {
        border-radius: 9px;
        background: #FFFFFF;
    }

    div[data-baseweb="select"] > div {
        border-radius: 9px;
        border-color: #DDE4EE;
    }

    [data-testid="stAlert"] {
        border-radius: 11px;
    }

    hr {
        border-color: #E5EAF1;
    }

    #MainMenu, footer {
        visibility: hidden;
    }

    @media (max-width: 900px) {
        .block-container { padding: 1rem 1rem 2rem; }
        .page-title { font-size: 25px; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# 3. DATA & MODEL LOADING
# =========================================================
@st.cache_data(show_spinner="Loading airline dataset...")
def load_data():
    data = pd.read_csv(DATA_PATH)
    data = data.drop_duplicates(subset="text").copy()
    data["clean_text"] = data["text"].fillna("").apply(clean_text)
    data = data[data["clean_text"].ne("")].copy()

    if "tweet_created" in data.columns:
        data["tweet_created"] = pd.to_datetime(
            data["tweet_created"], errors="coerce", utc=True
        )
    return data


@st.cache_resource(show_spinner="Loading trained AI model...")
def load_model():
    trained_model = joblib.load(MODEL_PATH)
    trained_vectorizer = joblib.load(VECTORIZER_PATH)
    return trained_model, trained_vectorizer


try:
    df = load_data()
    model, vectorizer = load_model()
except Exception as error:
    st.error(f"Project files could not be loaded: {error}")
    st.info(
        "Check that data/Tweets.csv and the trained model files exist "
        "inside the project folders."
    )
    st.stop()


# =========================================================
# 4. REUSABLE UI & ANALYTICS HELPERS
# =========================================================
def page_header(title, description, section="INTELLIGENCE WORKSPACE"):
    st.markdown(
        f"""
        <div class="topline">
            <div>
                <div class="eyebrow">{section}</div>
                <div class="page-title">{title}</div>
                <div class="page-description">{description}</div>
            </div>
            <div class="top-pill">● SYSTEM OPERATIONAL</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def metric_card(label, value, note="", accent="#4263EB"):
    st.markdown(
        f"""
        <div class="metric-card" style="--accent:{accent}">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def section_heading(title, meta="LIVE DATA"):
    st.markdown(
        f"""
        <div class="section-heading">
            <span>{title}</span><span>{meta}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def insight_card(kicker, value):
    st.markdown(
        f"""
        <div class="insight-card">
            <div class="insight-kicker">{kicker}</div>
            <div class="insight-value">{value}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def style_figure(fig, height=360, show_legend=True):
    fig.update_layout(
        template=PLOT_TEMPLATE,
        height=height,
        margin=dict(l=18, r=18, t=48, b=18),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="DM Sans, sans-serif", color="#536178", size=11),
        title=dict(font=dict(size=14, color="#1A2941"), x=0.03, xanchor="left"),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            font=dict(size=10),
        ) if show_legend else dict(),
    )
    fig.update_xaxes(showgrid=False, zeroline=False, linecolor="#E9EDF3")
    fig.update_yaxes(
        showgrid=True,
        gridcolor="#EEF1F5",
        zeroline=False,
        linecolor="#E9EDF3",
    )
    return fig


def sentiment_mix(data):
    counts = (
        data["airline_sentiment"]
        .value_counts()
        .reindex(["negative", "neutral", "positive"], fill_value=0)
        .rename_axis("Sentiment")
        .reset_index(name="Tweets")
    )
    return counts


def sentiment_bar(data):
    counts = sentiment_mix(data)
    fig = px.bar(
        counts,
        x="Sentiment",
        y="Tweets",
        color="Sentiment",
        color_discrete_map=COLORS,
        text="Tweets",
        title="Sentiment distribution",
    )
    fig.update_traces(textposition="outside", marker_line_width=0)
    fig.update_layout(showlegend=False)
    return style_figure(fig, 340, False)


def airline_stacked(data):
    grouped = (
        data.groupby(["airline", "airline_sentiment"])
        .size()
        .reset_index(name="Tweets")
    )
    fig = px.bar(
        grouped,
        x="airline",
        y="Tweets",
        color="airline_sentiment",
        color_discrete_map=COLORS,
        category_orders={"airline_sentiment": ["negative", "neutral", "positive"]},
        title="Sentiment mix by airline",
        barmode="stack",
    )
    fig.update_layout(legend_title_text="")
    return style_figure(fig, 370, True)


def negative_rate_chart(data):
    summary = (
        data.assign(is_negative=data["airline_sentiment"].eq("negative"))
        .groupby("airline", as_index=False)["is_negative"]
        .mean()
    )
    summary["Negative rate"] = summary["is_negative"] * 100
    summary = summary.sort_values("Negative rate", ascending=True)
    fig = px.bar(
        summary,
        x="Negative rate",
        y="airline",
        orientation="h",
        text=summary["Negative rate"].map(lambda x: f"{x:.1f}%"),
        title="Negative sentiment rate by airline",
        color="Negative rate",
        color_continuous_scale=["#F5C5C8", "#E45B66"],
    )
    fig.update_layout(coloraxis_showscale=False)
    fig.update_traces(textposition="outside")
    return style_figure(fig, 390, False)


def complaint_reason_chart(data):
    if "negativereason" not in data.columns:
        return None
    reasons = (
        data.loc[data["airline_sentiment"].eq("negative"), "negativereason"]
        .dropna()
        .value_counts()
        .head(12)
        .sort_values()
        .rename_axis("Reason")
        .reset_index(name="Complaints")
    )
    if reasons.empty:
        return None
    fig = px.bar(
        reasons,
        x="Complaints",
        y="Reason",
        orientation="h",
        text="Complaints",
        title="Most reported complaint drivers",
        color="Complaints",
        color_continuous_scale=["#F6C9CD", "#D94D5B"],
    )
    fig.update_layout(coloraxis_showscale=False)
    fig.update_traces(textposition="outside")
    return style_figure(fig, 430, False)


def sentiment_trend(data):
    if "tweet_created" not in data.columns:
        return None
    temp = data.dropna(subset=["tweet_created"]).copy()
    if temp.empty:
        return None
    temp["Date"] = temp["tweet_created"].dt.date
    trend = (
        temp.groupby(["Date", "airline_sentiment"])
        .size()
        .reset_index(name="Tweets")
    )
    fig = px.line(
        trend,
        x="Date",
        y="Tweets",
        color="airline_sentiment",
        color_discrete_map=COLORS,
        title="Sentiment activity over time",
        markers=True,
    )
    fig.update_traces(line=dict(width=2.5))
    return style_figure(fig, 360, True)


def apply_sentiment_filters(data, key_prefix="filter"):
    col1, col2 = st.columns(2)
    airlines = sorted(data["airline"].dropna().unique())
    sentiments = ["negative", "neutral", "positive"]

    with col1:
        selected_airlines = st.multiselect(
            "Airline",
            airlines,
            default=airlines,
            key=f"{key_prefix}_airlines",
        )
    with col2:
        selected_sentiments = st.multiselect(
            "Sentiment",
            sentiments,
            default=sentiments,
            key=f"{key_prefix}_sentiments",
        )

    return data[
        data["airline"].isin(selected_airlines)
        & data["airline_sentiment"].isin(selected_sentiments)
    ].copy()


def percentage(part, whole):
    return (part / whole * 100) if whole else 0


# =========================================================
# 5. SIDEBAR NAVIGATION
# =========================================================
with st.sidebar:
    st.markdown(
        """
        <div class="brand-lockup">
            <div class="brand-mark">✈</div>
            <div>
                <div class="brand-name">AeroSense</div>
                <div class="brand-sub">AI ANALYTICS PLATFORM</div>
            </div>
        </div>
        <div class="sidebar-label">WORKSPACE</div>
        """,
        unsafe_allow_html=True,
    )

    page = st.radio(
        "Navigation",
        NAV_ITEMS,
        label_visibility="collapsed",
        format_func=lambda item: {
            "Executive Overview": "◈   Executive Overview",
            "Sentiment Intelligence": "◉   Sentiment Intelligence",
            "Customer Complaints": "▤   Customer Complaints",
            "AI Prediction Studio": "✧   AI Prediction Studio",
            "Model Performance": "▥   Model Performance",
            "Data Explorer": "▦   Data Explorer",
        }[item],
    )

    st.markdown(
        f"""
        <div class="sidebar-status">
            <div><span class="status-dot"></span><span class="status-text">AI ENGINE ONLINE</span></div>
            <div style="font-size:10px;color:#8FA2BD;margin-top:8px;">
                Logistic Regression · Balanced
            </div>
            <div style="font-size:10px;color:#8FA2BD;margin-top:4px;">
                {len(df):,} validated tweet records
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        """
        <div style="padding:18px 8px 0;color:#7185A2;font-size:10px;line-height:1.8;">
            US AIRLINE CUSTOMER VOICE<br>
            NLP · MACHINE LEARNING · ANALYTICS<br><br>
            <span style="color:#9DAFC7;">AeroSense Intelligence v1.0</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


# =========================================================
# 6. EXECUTIVE OVERVIEW
# =========================================================
if page == "Executive Overview":
    page_header(
        "Executive Overview",
        "A strategic view of customer sentiment, airline performance and service experience.",
        "EXECUTIVE COMMAND CENTER",
    )

    total = len(df)
    counts = sentiment_mix(df).set_index("Sentiment")["Tweets"]
    negative = int(counts.get("negative", 0))
    neutral = int(counts.get("neutral", 0))
    positive = int(counts.get("positive", 0))
    neg_rate = percentage(negative, total)
    pos_rate = percentage(positive, total)

    airlines_count = df["airline"].nunique()
    complaint_count = (
        df.loc[df["airline_sentiment"].eq("negative"), "negativereason"].notna().sum()
        if "negativereason" in df.columns else 0
    )

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        metric_card("Total conversations", f"{total:,}", "Analyzed tweet records", "#4263EB")
    with k2:
        metric_card("Negative sentiment", f"{negative:,}", f"{neg_rate:.1f}% of all conversations", "#E45B66")
    with k3:
        metric_card("Positive sentiment", f"{positive:,}", f"{pos_rate:.1f}% of all conversations", "#24A681")
    with k4:
        metric_card("Airlines monitored", f"{airlines_count}", "Across the US airline dataset", "#E7A63D")

    section_heading("Customer sentiment landscape", "PORTFOLIO-WIDE VIEW")
    left, right = st.columns([0.9, 1.35], gap="large")
    with left:
        mix = sentiment_mix(df)
        fig = px.pie(
            mix,
            names="Sentiment",
            values="Tweets",
            hole=0.72,
            color="Sentiment",
            color_discrete_map=COLORS,
            title="Overall sentiment share",
        )
        fig.update_traces(
            textinfo="percent",
            textfont_size=12,
            marker=dict(line=dict(color="#FFFFFF", width=4)),
        )
        fig.add_annotation(
            text=f"<b>{total:,}</b><br><span style='font-size:10px;color:#8793A5'>TWEETS</span>",
            x=0.5, y=0.5, showarrow=False,
            font=dict(size=20, color="#17243A"),
        )
        fig.update_layout(showlegend=True, legend_title_text="")
        st.plotly_chart(style_figure(fig, 350, True), use_container_width=True)

    with right:
        st.plotly_chart(airline_stacked(df), use_container_width=True)

    section_heading("Airline experience benchmark", "NEGATIVE SENTIMENT")
    st.plotly_chart(negative_rate_chart(df), use_container_width=True)

    section_heading("Executive signals", "AUTOMATED DATA OBSERVATIONS")
    worst_airline = (
        df.assign(_negative=df["airline_sentiment"].eq("negative"))
        .groupby("airline")["_negative"].mean().sort_values(ascending=False)
    )
    top_reason = (
        df.loc[df["airline_sentiment"].eq("negative"), "negativereason"].dropna().value_counts()
        if "negativereason" in df.columns else pd.Series(dtype=int)
    )
    a, b, c = st.columns(3)
    with a:
        insight_card("Highest negative rate", f"{worst_airline.index[0]} · {worst_airline.iloc[0]:.1%}" if not worst_airline.empty else "Not available")
    with b:
        insight_card("Most reported complaint", f"{top_reason.index[0]} · {top_reason.iloc[0]:,} mentions" if not top_reason.empty else "Not available")
    with c:
        insight_card("Records with complaint reason", f"{complaint_count:,}")


# =========================================================
# 7. SENTIMENT INTELLIGENCE
# =========================================================
elif page == "Sentiment Intelligence":
    page_header(
        "Sentiment Intelligence",
        "Explore the distribution and movement of customer opinions across airlines.",
        "CUSTOMER EXPERIENCE ANALYTICS",
    )

    filtered = apply_sentiment_filters(df, "sentiment")
    if filtered.empty:
        st.warning("No records match the selected filters.")
    else:
        total = len(filtered)
        negative_pct = percentage((filtered["airline_sentiment"] == "negative").sum(), total)
        neutral_pct = percentage((filtered["airline_sentiment"] == "neutral").sum(), total)
        positive_pct = percentage((filtered["airline_sentiment"] == "positive").sum(), total)

        k1, k2, k3, k4 = st.columns(4)
        with k1:
            metric_card("Filtered records", f"{total:,}", "Current filter selection", "#4263EB")
        with k2:
            metric_card("Negative share", f"{negative_pct:.1f}%", "Customer dissatisfaction", "#E45B66")
        with k3:
            metric_card("Neutral share", f"{neutral_pct:.1f}%", "Neither positive nor negative", "#E7A63D")
        with k4:
            metric_card("Positive share", f"{positive_pct:.1f}%", "Positive customer signals", "#24A681")

        section_heading("Sentiment composition", "FILTERED DATA")
        c1, c2 = st.columns(2, gap="large")
        with c1:
            st.plotly_chart(sentiment_bar(filtered), use_container_width=True)
        with c2:
            st.plotly_chart(airline_stacked(filtered), use_container_width=True)

        section_heading("Conversation trend", "TIME SERIES")
        trend = sentiment_trend(filtered)
        if trend is not None:
            st.plotly_chart(trend, use_container_width=True)
        else:
            st.info("A usable tweet_created date column is not available for trend analysis.")

        section_heading("Airline sentiment summary", "RANKED BREAKDOWN")
        summary = (
            filtered.groupby(["airline", "airline_sentiment"])
            .size().unstack(fill_value=0)
            .reindex(columns=["negative", "neutral", "positive"], fill_value=0)
        )
        summary["Total"] = summary.sum(axis=1)
        summary["Negative rate"] = (
            summary["negative"] / summary["Total"].replace(0, np.nan)
        )
        summary = summary.sort_values("Negative rate", ascending=False)
        display = summary.reset_index()
        display["Negative rate"] = display["Negative rate"].map(lambda x: f"{x:.1%}")
        st.dataframe(display, use_container_width=True, hide_index=True)


# =========================================================
# 8. CUSTOMER COMPLAINTS
# =========================================================
elif page == "Customer Complaints":
    page_header(
        "Customer Complaints",
        "Identify recurring service failures and understand the drivers of negative feedback.",
        "VOICE OF CUSTOMER",
    )

    negative_df = df[df["airline_sentiment"].eq("negative")].copy()
    total_negative = len(negative_df)
    reason_col = "negativereason" in negative_df.columns
    reason_df = negative_df.dropna(subset=["negativereason"]) if reason_col else negative_df.iloc[0:0]
    reason_total = len(reason_df)

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        metric_card("Negative conversations", f"{total_negative:,}", "All negative sentiment records", "#E45B66")
    with k2:
        metric_card("Classified complaints", f"{reason_total:,}", "Records with a reason label", "#4263EB")
    with k3:
        metric_card("Unclassified negatives", f"{total_negative - reason_total:,}", "No complaint reason supplied", "#E7A63D")
    with k4:
        metric_card("Complaint categories", f"{reason_df['negativereason'].nunique() if reason_col else 0}", "Distinct reason labels", "#24A681")

    section_heading("Primary complaint drivers", "NEGATIVE RECORDS")
    chart = complaint_reason_chart(df)
    if chart is not None:
        st.plotly_chart(chart, use_container_width=True)
    else:
        st.info("No complaint reason data is available.")

    section_heading("Complaint patterns by airline", "CROSS-AIRLINE COMPARISON")
    if reason_col and not reason_df.empty:
        pivot = pd.crosstab(reason_df["airline"], reason_df["negativereason"])
        fig = px.imshow(
            pivot,
            text_auto=True,
            aspect="auto",
            color_continuous_scale="Reds",
            title="Complaint reason intensity by airline",
            labels={"x": "Complaint reason", "y": "Airline", "color": "Tweets"},
        )
        st.plotly_chart(style_figure(fig, 440, False), use_container_width=True)

        complaint_table = (
            reason_df.groupby(["airline", "negativereason"])
            .size().reset_index(name="Complaints")
            .sort_values("Complaints", ascending=False)
        )
        section_heading("Detailed complaint register", "SORTED BY VOLUME")
        st.dataframe(complaint_table, use_container_width=True, hide_index=True)


# =========================================================
# 9. AI PREDICTION STUDIO
# =========================================================
elif page == "AI Prediction Studio":
    page_header(
        "AI Prediction Studio",
        "Use the trained NLP model to classify a customer message or process a CSV batch.",
        "MODEL INFERENCE LAB",
    )

    tab_single, tab_batch = st.tabs(["✧  Single message", "▦  Batch prediction"])

    with tab_single:
        st.markdown("#### Analyze a customer message")
        st.caption("Enter a tweet or customer comment. The model will return its predicted sentiment and class probabilities.")
        tweet = st.text_area(
            "Customer message",
            placeholder="Example: My flight was delayed for hours and nobody helped us...",
            height=145,
            key="single_tweet",
        )

        if st.button("Run sentiment analysis", type="primary", key="single_predict"):
            if not tweet.strip():
                st.warning("Enter a message before running the analysis.")
            else:
                cleaned = clean_text(tweet)
                if not cleaned:
                    st.warning("The message does not contain enough usable text.")
                else:
                    transformed = vectorizer.transform([cleaned])
                    prediction = model.predict(transformed)[0]
                    probabilities = model.predict_proba(transformed)[0]
                    confidence = float(np.max(probabilities))
                    prob_df = pd.DataFrame({
                        "Sentiment": model.classes_,
                        "Probability": probabilities,
                    }).sort_values("Probability", ascending=True)

                    result_color = COLORS.get(prediction, COLORS["navy"])
                    st.markdown(
                        f"""
                        <div style="background:#FFFFFF;border:1px solid #E5EAF1;
                        border-left:5px solid {result_color};border-radius:14px;
                        padding:22px 24px;margin-top:18px;">
                            <div style="font-size:10px;letter-spacing:1.3px;
                            color:#8793A5;font-weight:800;">MODEL PREDICTION</div>
                            <div style="font-size:30px;font-weight:800;
                            color:{result_color};margin-top:7px;">
                                {prediction.upper()}
                            </div>
                            <div style="font-size:12px;color:#8290A5;margin-top:5px;">
                                Highest class probability: {confidence:.1%}
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                    fig = px.bar(
                        prob_df,
                        x="Probability",
                        y="Sentiment",
                        orientation="h",
                        color="Sentiment",
                        color_discrete_map=COLORS,
                        text=prob_df["Probability"].map(lambda x: f"{x:.1%}"),
                        title="Class probability distribution",
                    )
                    fig.update_layout(xaxis_tickformat=".0%", showlegend=False, xaxis_range=[0, 1])
                    fig.update_traces(textposition="outside")
                    st.plotly_chart(style_figure(fig, 300, False), use_container_width=True)

                    with st.expander("View processed message"):
                        st.write(cleaned)

    with tab_batch:
        st.markdown("#### Batch CSV classification")
        st.caption("Upload a CSV file containing a column named text. The output includes the predicted sentiment and confidence score.")
        uploaded_file = st.file_uploader(
            "Choose CSV file",
            type=["csv"],
            key="batch_upload",
        )

        if uploaded_file is not None:
            try:
                batch_df = pd.read_csv(uploaded_file)
                if "text" not in batch_df.columns:
                    st.error("The uploaded CSV must contain a column named 'text'.")
                else:
                    st.write(f"**{len(batch_df):,}** records detected.")
                    if st.button("Process batch", type="primary", key="batch_run"):
                        result_df = batch_df.copy()
                        result_df["clean_text"] = result_df["text"].fillna("").apply(clean_text)
                        valid_mask = result_df["clean_text"].ne("")
                        result_df["predicted_sentiment"] = pd.NA
                        result_df["prediction_confidence"] = np.nan

                        if valid_mask.any():
                            matrix = vectorizer.transform(result_df.loc[valid_mask, "clean_text"])
                            predictions = model.predict(matrix)
                            probabilities = model.predict_proba(matrix)
                            result_df.loc[valid_mask, "predicted_sentiment"] = predictions
                            result_df.loc[valid_mask, "prediction_confidence"] = probabilities.max(axis=1)

                        result_df = result_df.drop(columns=["clean_text"])
                        st.session_state["batch_results"] = result_df
                        st.success("Batch prediction completed.")

                    if "batch_results" in st.session_state:
                        result_df = st.session_state["batch_results"]
                        valid_results = result_df["predicted_sentiment"].dropna()
                        r1, r2, r3 = st.columns(3)
                        with r1:
                            metric_card("Processed records", f"{len(result_df):,}", "Uploaded rows", "#4263EB")
                        with r2:
                            metric_card("Classified records", f"{len(valid_results):,}", "Non-empty text values", "#24A681")
                        with r3:
                            metric_card("Average confidence", f"{result_df['prediction_confidence'].mean():.1%}" if result_df["prediction_confidence"].notna().any() else "N/A", "Across classified records", "#E7A63D")

                        st.dataframe(result_df, use_container_width=True, hide_index=True)
                        csv_bytes = result_df.to_csv(index=False).encode("utf-8-sig")
                        st.download_button(
                            "Download prediction results",
                            data=csv_bytes,
                            file_name="aerosense_batch_predictions.csv",
                            mime="text/csv",
                        )
            except Exception as error:
                st.error(f"Could not process the uploaded file: {error}")


# =========================================================
# 10. MODEL PERFORMANCE
# =========================================================
elif page == "Model Performance":
    page_header(
        "Model Performance",
        "Review model selection metrics and evaluate the deployed classifier on a held-out test split.",
        "MODEL GOVERNANCE",
    )

    if COMPARISON_PATH.exists():
        results = pd.read_csv(COMPARISON_PATH)
        metric_columns = [
            "Accuracy", "Precision (macro)", "Recall (macro)", "F1 (macro)"
        ]
        if all(column in results.columns for column in metric_columns):
            section_heading("Model comparison", "TRAINING EXPERIMENTS")
            styled_results = results.style.format({column: "{:.2%}" for column in metric_columns})
            st.dataframe(styled_results, use_container_width=True, hide_index=True)

            selected_metric = st.selectbox(
                "Evaluation metric",
                metric_columns,
                index=3,
            )
            fig = px.bar(
                results,
                x="Model",
                y=selected_metric,
                color="Model",
                text=results[selected_metric].map(lambda x: f"{x:.1%}"),
                title=f"Model comparison · {selected_metric}",
                color_discrete_sequence=["#4263EB", "#24A681", "#E7A63D"],
            )
            fig.update_layout(showlegend=False, yaxis_tickformat=".0%", yaxis_range=[0, 1])
            fig.update_traces(textposition="outside")
            st.plotly_chart(style_figure(fig, 350, False), use_container_width=True)
        else:
            st.warning("The model comparison file is missing one or more expected metric columns.")
    else:
        st.warning("Model comparison file was not found.")

    section_heading("Deployed model evaluation", "HELD-OUT TEST SET")
    X_train, X_test, y_train, y_test = train_test_split(
        df["clean_text"],
        df["airline_sentiment"],
        test_size=0.2,
        random_state=42,
        stratify=df["airline_sentiment"],
    )
    X_test_tfidf = vectorizer.transform(X_test)
    predictions = model.predict(X_test_tfidf)

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(y_test, predictions, average="macro", zero_division=0)
    recall = recall_score(y_test, predictions, average="macro", zero_division=0)
    f1 = f1_score(y_test, predictions, average="macro", zero_division=0)

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        metric_card("Accuracy", f"{accuracy:.1%}", "Overall correct predictions", "#4263EB")
    with m2:
        metric_card("Macro precision", f"{precision:.1%}", "Average class precision", "#24A681")
    with m3:
        metric_card("Macro recall", f"{recall:.1%}", "Average class recall", "#E7A63D")
    with m4:
        metric_card("Macro F1", f"{f1:.1%}", "Balanced class performance", "#8B72D8")

    report = classification_report(
        y_test, predictions, output_dict=True, zero_division=0
    )
    report_df = pd.DataFrame(report).transpose()
    section_heading("Classification report", "PER-CLASS EVALUATION")
    st.dataframe(
        report_df.style.format({
            "precision": "{:.3f}",
            "recall": "{:.3f}",
            "f1-score": "{:.3f}",
        }),
        use_container_width=True,
    )

    labels = ["negative", "neutral", "positive"]
    cm = confusion_matrix(y_test, predictions, labels=labels)
    section_heading("Confusion matrix", "ACTUAL VS PREDICTED")
    fig = px.imshow(
        cm,
        x=labels,
        y=labels,
        text_auto=True,
        color_continuous_scale="Blues",
        aspect="auto",
        labels={"x": "Predicted sentiment", "y": "Actual sentiment", "color": "Tweets"},
    )
    fig.update_layout(title="Confusion matrix")
    st.plotly_chart(style_figure(fig, 390, False), use_container_width=True)


# =========================================================
# 11. DATA EXPLORER
# =========================================================
elif page == "Data Explorer":
    page_header(
        "Data Explorer",
        "Search, filter and inspect the underlying airline conversation dataset.",
        "DATA MANAGEMENT",
    )

    total_missing = int(df.isna().sum().sum())
    d1, d2, d3, d4 = st.columns(4)
    with d1:
        metric_card("Total records", f"{len(df):,}", "After cleaning and deduplication", "#4263EB")
    with d2:
        metric_card("Data columns", f"{len(df.columns):,}", "Available dataset fields", "#24A681")
    with d3:
        metric_card("Missing cells", f"{total_missing:,}", "Across all columns", "#E7A63D")
    with d4:
        metric_card("Airlines", f"{df['airline'].nunique():,}", "Distinct airline entities", "#8B72D8")

    section_heading("Dataset filters", "INTERACTIVE QUERY")
    search_text = st.text_input(
        "Search within tweet text",
        placeholder="Type a keyword or phrase...",
    )
    f1, f2 = st.columns(2)
    with f1:
        selected_airlines = st.multiselect(
            "Airline",
            sorted(df["airline"].dropna().unique()),
            key="explorer_airlines",
        )
    with f2:
        selected_sentiments = st.multiselect(
            "Sentiment",
            ["negative", "neutral", "positive"],
            key="explorer_sentiments",
        )

    filtered_df = df.copy()
    if search_text:
        filtered_df = filtered_df[
            filtered_df["text"].fillna("").str.contains(
                search_text, case=False, regex=False
            )
        ]
    if selected_airlines:
        filtered_df = filtered_df[filtered_df["airline"].isin(selected_airlines)]
    if selected_sentiments:
        filtered_df = filtered_df[
            filtered_df["airline_sentiment"].isin(selected_sentiments)
        ]

    section_heading("Filtered records", f"{len(filtered_df):,} MATCHING ROWS")
    display_columns = [
        column for column in [
            "airline", "airline_sentiment", "negativereason",
            "text", "tweet_created", "tweet_location",
        ]
        if column in filtered_df.columns
    ]
    st.dataframe(
        filtered_df[display_columns],
        use_container_width=True,
        hide_index=True,
        height=430,
    )

    csv_data = filtered_df.to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        "Download filtered dataset",
        data=csv_data,
        file_name="aerosense_filtered_tweets.csv",
        mime="text/csv",
    )

    section_heading("Data quality profile", "MISSING VALUE AUDIT")
    missing = (
        df.isna().sum()
        .rename_axis("Column")
        .reset_index(name="Missing values")
    )
    missing = missing[missing["Missing values"] > 0].sort_values(
        "Missing values", ascending=True
    )
    if not missing.empty:
        fig = px.bar(
            missing,
            x="Missing values",
            y="Column",
            orientation="h",
            text="Missing values",
            title="Missing values by field",
            color="Missing values",
            color_continuous_scale=["#C9D6F8", "#4263EB"],
        )
        fig.update_layout(coloraxis_showscale=False)
        fig.update_traces(textposition="outside")
        st.plotly_chart(style_figure(fig, max(300, 35 * len(missing)), False), use_container_width=True)
    else:
        st.success("No missing values were detected in the loaded dataset.")


# =========================================================
# 12. FOOTER
# =========================================================
st.markdown(
    """
    <div style="margin-top:38px;padding-top:16px;border-top:1px solid #E4E9F0;
    display:flex;justify-content:space-between;gap:12px;flex-wrap:wrap;">
        <span style="font-size:10px;color:#98A3B3;font-weight:700;letter-spacing:.7px;">
            AEROSENSE · US AIRLINE SENTIMENT INTELLIGENCE
        </span>
        <span style="font-size:10px;color:#98A3B3;">
            Python · NLP · Machine Learning · Streamlit
        </span>
    </div>
    """,
    unsafe_allow_html=True,
)
