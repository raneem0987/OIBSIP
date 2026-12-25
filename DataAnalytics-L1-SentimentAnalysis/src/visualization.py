
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd


# Project color palette
SENTIMENT_COLORS = {
    "negative": "#EF4444",
    "neutral": "#F59E0B",
    "positive": "#10B981"
}

BACKGROUND = "#FFFFFF"
TEXT_COLOR = "#1F2937"


def sentiment_distribution(df):
    counts = (
        df["airline_sentiment"]
        .value_counts()
        .rename_axis("Sentiment")
        .reset_index(name="Tweets")
    )

    fig = px.pie(
        counts,
        names="Sentiment",
        values="Tweets",
        hole=0.65,
        color="Sentiment",
        color_discrete_map=SENTIMENT_COLORS,
        title="Sentiment Distribution"
    )

    fig.update_traces(
        textinfo="percent+label",
        textposition="inside"
    )

    fig.update_layout(
        paper_bgcolor=BACKGROUND,
        plot_bgcolor=BACKGROUND,
        font_color=TEXT_COLOR,
        legend_title_text="Sentiment"
    )

    return fig


def airline_sentiment_comparison(df):
    counts = (
        df.groupby(["airline", "airline_sentiment"])
        .size()
        .reset_index(name="Tweets")
    )

    fig = px.bar(
        counts,
        x="airline",
        y="Tweets",
        color="airline_sentiment",
        barmode="group",
        color_discrete_map=SENTIMENT_COLORS,
        title="Sentiment by Airline",
        labels={
            "airline": "Airline",
            "Tweets": "Number of Tweets",
            "airline_sentiment": "Sentiment"
        }
    )

    fig.update_layout(
        paper_bgcolor=BACKGROUND,
        plot_bgcolor=BACKGROUND,
        font_color=TEXT_COLOR,
        xaxis_title="Airline",
        yaxis_title="Number of Tweets"
    )

    return fig


def airline_negative_rate(df):
    negative_rate = (
        df.assign(
            is_negative=df["airline_sentiment"].eq("negative")
        )
        .groupby("airline")["is_negative"]
        .mean()
        .mul(100)
        .reset_index(name="Negative Rate")
        .sort_values("Negative Rate", ascending=True)
    )

    fig = px.bar(
        negative_rate,
        x="Negative Rate",
        y="airline",
        orientation="h",
        title="Negative Sentiment Rate by Airline",
        text="Negative Rate",
        labels={
            "airline": "Airline",
            "Negative Rate": "Negative Tweets (%)"
        }
    )

    fig.update_traces(
        marker_color="#EF4444",
        texttemplate="%{text:.1f}%",
        textposition="outside"
    )

    fig.update_layout(
        paper_bgcolor=BACKGROUND,
        plot_bgcolor=BACKGROUND,
        font_color=TEXT_COLOR
    )

    return fig


def complaint_reasons(df):
    if "negativereason" not in df.columns:
        return None

    complaints = (
        df[df["airline_sentiment"] == "negative"]
        ["negativereason"]
        .dropna()
        .value_counts()
        .reset_index()
    )

    complaints.columns = ["Complaint Reason", "Tweets"]

    fig = px.bar(
        complaints.sort_values("Tweets"),
        x="Tweets",
        y="Complaint Reason",
        orientation="h",
        title="Top Customer Complaint Reasons",
        color="Tweets",
        color_continuous_scale="Reds"
    )

    fig.update_layout(
        paper_bgcolor=BACKGROUND,
        plot_bgcolor=BACKGROUND,
        font_color=TEXT_COLOR,
        coloraxis_showscale=False
    )

    return fig


def sentiment_over_time(df):
    if "tweet_created" not in df.columns:
        return None

    data = df.copy()

    data["tweet_created"] = pd.to_datetime(
        data["tweet_created"],
        errors="coerce",
        utc=True
    )

    data = data.dropna(subset=["tweet_created"])

    data["Date"] = data["tweet_created"].dt.date

    daily = (
        data.groupby(["Date", "airline_sentiment"])
        .size()
        .reset_index(name="Tweets")
    )

    fig = px.line(
        daily,
        x="Date",
        y="Tweets",
        color="airline_sentiment",
        markers=True,
        color_discrete_map=SENTIMENT_COLORS,
        title="Sentiment Trends Over Time"
    )

    fig.update_layout(
        paper_bgcolor=BACKGROUND,
        plot_bgcolor=BACKGROUND,
        font_color=TEXT_COLOR,
        xaxis_title="Date",
        yaxis_title="Number of Tweets"
    )

    return fig
