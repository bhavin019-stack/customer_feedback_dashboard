"""
sentiment_engine.py — TextBlob-based sentiment analysis utilities
"""

import pandas as pd
from textblob import TextBlob


def analyze_sentiment(text: str) -> dict:
    """
    Returns polarity, subjectivity, label, and emoji for a given text.
    Polarity: -1.0 (very negative) to +1.0 (very positive)
    Subjectivity: 0.0 (objective) to 1.0 (subjective)
    """
    blob = TextBlob(str(text))
    polarity = blob.sentiment.polarity
    subjectivity = blob.sentiment.subjectivity

    if polarity > 0.2:
        label = "Positive"
        emoji = "😊"
        color = "#22c55e"
    elif polarity < -0.2:
        label = "Negative"
        emoji = "😠"
        color = "#ef4444"
    else:
        label = "Neutral"
        emoji = "😐"
        color = "#f59e0b"

    return {
        "polarity": round(polarity, 4),
        "subjectivity": round(subjectivity, 4),
        "label": label,
        "emoji": emoji,
        "color": color,
    }


def enrich_dataframe(df: pd.DataFrame, text_col: str = "feedback") -> pd.DataFrame:
    """
    Adds sentiment columns to the dataframe in-place (returns copy).
    """
    df = df.copy()
    results = df[text_col].apply(analyze_sentiment).apply(pd.Series)
    df = pd.concat([df, results], axis=1)

    # Sentiment score bucket for histogram
    df["polarity_bucket"] = pd.cut(
        df["polarity"],
        bins=[-1.01, -0.5, -0.2, 0.2, 0.5, 1.01],
        labels=["Very Negative", "Negative", "Neutral", "Positive", "Very Positive"],
    )
    return df


def get_summary_stats(df: pd.DataFrame) -> dict:
    """
    Returns high-level KPIs for the metric cards.
    """
    total = len(df)
    pos = (df["label"] == "Positive").sum()
    neg = (df["label"] == "Negative").sum()
    neu = (df["label"] == "Neutral").sum()
    avg_polarity = df["polarity"].mean()
    avg_rating = df["rating"].mean() if "rating" in df.columns else None

    return {
        "total": total,
        "positive": int(pos),
        "negative": int(neg),
        "neutral": int(neu),
        "positive_pct": round(pos / total * 100, 1) if total else 0,
        "negative_pct": round(neg / total * 100, 1) if total else 0,
        "avg_polarity": round(avg_polarity, 3),
        "avg_rating": round(avg_rating, 2) if avg_rating is not None else "N/A",
    }
