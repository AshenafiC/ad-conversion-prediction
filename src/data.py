"""Load clicked ads, add safe features and split by time. Other scripts use this file."""
import duckdb
import numpy as np

# Known only after the sale, so the model must never see them.
LEAKED = ["conversion_timestamp", "conversion_id", "attribution", "click_pos", "click_nb"]

CATEGORIES = ["campaign"] + [f"cat{i}" for i in range(1, 10)]
NUMBERS = ["cost", "hour", "earlier_ads", "earlier_clicks",
           "clicked_before", "log_since_last_click"]
FEATURES = CATEGORIES + NUMBERS


def load_clicks(path="data/sample.parquet"):
    """User history counts only EARLIER rows (1 PRECEDING), never later ones.
    The fixed row order makes every run give the same result."""
    df = duckdb.sql(f"""
        SELECT * FROM (
            SELECT *,
                   (timestamp % 86400) // 3600 AS hour,
                   count(*) OVER past AS earlier_ads,
                   coalesce(sum(click) OVER past, 0) AS earlier_clicks
            FROM '{path}'
            WINDOW past AS (PARTITION BY uid ORDER BY timestamp, campaign, cost
                            ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING)
        ) WHERE click = 1
        ORDER BY timestamp, uid, campaign, cost
    """).df()
    seconds = df["time_since_last_click"]
    df["clicked_before"] = (seconds >= 0).astype(int)
    df["log_since_last_click"] = np.log1p(seconds.clip(lower=0))
    return df


def split_by_time(df):
    """Train on the past, tune on the days after it, keep the last days for the end."""
    train = df[df["day"] <= 20].copy()
    valid = df[(df["day"] >= 21) & (df["day"] <= 24)].copy()
    test = df[df["day"] >= 25].copy()
    return train, valid, test


def encode_categories(train, *others, min_clicks=50):
    """Number the common values, learned from training only. 0 = rare or never seen."""
    all_codes = {}
    for col in CATEGORIES:
        counts = train[col].value_counts()
        common = counts[counts >= min_clicks].index
        codes = {int(value): i + 1 for i, value in enumerate(common)}
        for part in (train, *others):
            part[col] = part[col].map(codes).fillna(0).astype(int)
        all_codes[col] = codes
    return all_codes