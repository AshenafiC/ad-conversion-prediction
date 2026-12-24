"""Load clicked ads and split them by time. Every later script uses this file."""
import duckdb

# Known only after the sale, so the model must never see them.
LEAKED = ["conversion_timestamp", "conversion_id", "attribution", "click_pos", "click_nb"]


def load_clicks():
    return duckdb.sql("SELECT * FROM 'data/sample.parquet' WHERE click = 1").df()


def split_by_time(df):
    """Train on the past, tune on the days after it, keep the last days for the end."""
    train = df[df["day"] <= 20]
    valid = df[(df["day"] >= 21) & (df["day"] <= 24)]
    test = df[df["day"] >= 25]
    return train, valid, test