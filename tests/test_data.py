import pandas as pd

from data import CATEGORIES, FEATURES, LEAKED, load_clicks, split_by_time


def test_no_leaked_column_is_used():
    assert not set(FEATURES) & set(LEAKED)


def test_days_never_overlap():
    train, valid, test = split_by_time(pd.DataFrame({"day": range(1, 32)}))
    assert train["day"].max() < valid["day"].min()
    assert valid["day"].max() < test["day"].min()
    assert len(train) + len(valid) + len(test) == 31


def test_history_counts_only_earlier_ads(tmp_path):
    """One user sees three ads and clicks all of them."""
    ads = pd.DataFrame({"timestamp": [10, 20, 30], "uid": 1, "click": 1,
                        "time_since_last_click": [-1, 10, 10], "day": 1, "cost": 0.1})
    for col in CATEGORIES:
        ads[col] = 1
    path = tmp_path / "ads.parquet"
    ads.to_parquet(path)
    clicks = load_clicks(path.as_posix()).sort_values("timestamp")
    assert clicks["earlier_ads"].tolist() == [0, 1, 2]
    assert clicks["earlier_clicks"].tolist() == [0, 1, 2]