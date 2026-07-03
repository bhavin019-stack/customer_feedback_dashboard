"""
charts.py — All Plotly chart builders for the dashboard
"""

import plotly.express as px
import plotly.graph_objects as go
import pandas as pd


PALETTE = {
    "Positive": "#22c55e",
    "Neutral": "#f59e0b",
    "Negative": "#ef4444",
}

BG = "rgba(0,0,0,0)"
FONT = dict(family="Inter, system-ui, sans-serif", color="#e2e8f0")
LAYOUT_BASE = dict(
    paper_bgcolor=BG,
    plot_bgcolor=BG,
    font=FONT,
    margin=dict(l=20, r=20, t=40, b=20),
)


def sentiment_donut(df: pd.DataFrame) -> go.Figure:
    counts = df["label"].value_counts().reset_index()
    counts.columns = ["label", "count"]
    colors = [PALETTE.get(l, "#94a3b8") for l in counts["label"]]
    fig = go.Figure(
        go.Pie(
            labels=counts["label"],
            values=counts["count"],
            hole=0.62,
            marker_colors=colors,
            textinfo="label+percent",
            textfont=dict(size=13, color="#e2e8f0"),
            hovertemplate="<b>%{label}</b><br>Count: %{value}<br>%{percent}<extra></extra>",
        )
    )
    fig.update_layout(
        **LAYOUT_BASE,
        showlegend=False,
        annotations=[
            dict(
                text=f"<b>{len(df)}</b><br>Reviews",
                x=0.5, y=0.5, font_size=16,
                font_color="#e2e8f0", showarrow=False,
            )
        ],
    )
    return fig


def rating_bar(df: pd.DataFrame) -> go.Figure:
    counts = df["rating"].value_counts().sort_index().reset_index()
    counts.columns = ["rating", "count"]
    fig = px.bar(
        counts, x="rating", y="count",
        color="count",
        color_continuous_scale=["#ef4444", "#f59e0b", "#22c55e"],
        labels={"rating": "Star Rating", "count": "Number of Reviews"},
    )
    fig.update_traces(marker_line_width=0)
    fig.update_layout(
        **LAYOUT_BASE,
        coloraxis_showscale=False,
        xaxis=dict(tickmode="linear", gridcolor="#334155"),
        yaxis=dict(gridcolor="#334155"),
    )
    return fig


def polarity_histogram(df: pd.DataFrame) -> go.Figure:
    fig = px.histogram(
        df, x="polarity", nbins=20,
        color_discrete_sequence=["#6366f1"],
        labels={"polarity": "Sentiment Polarity Score", "count": "Count"},
    )
    fig.add_vline(x=0, line_dash="dash", line_color="#94a3b8", annotation_text="Neutral")
    fig.update_traces(marker_line_width=0)
    fig.update_layout(
        **LAYOUT_BASE,
        xaxis=dict(gridcolor="#334155"),
        yaxis=dict(gridcolor="#334155"),
    )
    return fig


def sentiment_by_category(df: pd.DataFrame) -> go.Figure:
    grp = (
        df.groupby(["category", "label"])
        .size()
        .reset_index(name="count")
    )
    fig = px.bar(
        grp, x="category", y="count", color="label",
        barmode="group",
        color_discrete_map=PALETTE,
        labels={"category": "Category", "count": "Feedback Count", "label": "Sentiment"},
    )
    fig.update_traces(marker_line_width=0)
    fig.update_layout(
        **LAYOUT_BASE,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        xaxis=dict(gridcolor="#334155"),
        yaxis=dict(gridcolor="#334155"),
    )
    return fig


def trend_over_time(df: pd.DataFrame) -> go.Figure:
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df["month"] = df["date"].dt.to_period("M").astype(str)
    grp = df.groupby(["month", "label"]).size().reset_index(name="count")

    fig = go.Figure()
    for label, color in PALETTE.items():
        sub = grp[grp["label"] == label]
        fig.add_trace(go.Scatter(
            x=sub["month"], y=sub["count"],
            name=label, mode="lines+markers",
            line=dict(color=color, width=2.5),
            marker=dict(size=7),
        ))
    fig.update_layout(
        **LAYOUT_BASE,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        xaxis=dict(gridcolor="#334155", title="Month"),
        yaxis=dict(gridcolor="#334155", title="Count"),
    )
    return fig


def polarity_vs_rating(df: pd.DataFrame) -> go.Figure:
    fig = px.scatter(
        df, x="rating", y="polarity",
        color="label",
        color_discrete_map=PALETTE,
        hover_data=["customer_name", "category", "feedback"],
        labels={"rating": "Star Rating", "polarity": "Sentiment Polarity"},
        size_max=10,
    )
    fig.update_traces(marker=dict(size=9, opacity=0.8, line=dict(width=0)))
    fig.update_layout(
        **LAYOUT_BASE,
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
        xaxis=dict(gridcolor="#334155"),
        yaxis=dict(gridcolor="#334155"),
    )
    return fig


def subjectivity_gauge(avg_subjectivity: float) -> go.Figure:
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=round(avg_subjectivity, 3),
        domain={"x": [0, 1], "y": [0, 1]},
        title={"text": "Avg Subjectivity", "font": {"color": "#e2e8f0", "size": 14}},
        gauge={
            "axis": {"range": [0, 1], "tickcolor": "#e2e8f0"},
            "bar": {"color": "#6366f1"},
            "bgcolor": "#1e293b",
            "steps": [
                {"range": [0, 0.33], "color": "#0f172a"},
                {"range": [0.33, 0.66], "color": "#1e293b"},
                {"range": [0.66, 1], "color": "#334155"},
            ],
        },
        number={"font": {"color": "#e2e8f0"}},
    ))
    fig.update_layout(**LAYOUT_BASE, height=220)
    return fig
