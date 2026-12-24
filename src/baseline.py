"""Two simple baselines. A real model must beat both of them."""
import duckdb
import numpy as np
from sklearn.metrics import average_precision_score, log_loss

from data import load_clicks, split_by_time

print("=== Is cpo safe to use? ===")
print(duckdb.sql("""
    SELECT count(*) AS campaigns,
           sum((cpo_values > 1)::INT) AS campaigns_with_many_cpo,
           round(avg(cpo_values), 1) AS avg_cpo_values_per_campaign
    FROM (SELECT campaign, count(DISTINCT cpo) AS cpo_values
          FROM 'data/sample.parquet' WHERE click = 1 GROUP BY campaign)
""").df().to_string(index=False))

train, valid, test = split_by_time(load_clicks())
print("\n=== Time split ===")
for name, part in [("train", train), ("valid", valid), ("test", test)]:
    print(f"{name}: {len(part):,} clicks")

overall = train["conversion"].mean()

# Campaign rate from TRAINING days only. Small campaigns are pulled towards
# the overall rate, as if each one had 100 extra average clicks.
stats = train.groupby("campaign")["conversion"].agg(["sum", "count"])
rate = (stats["sum"] + 100 * overall) / (stats["count"] + 100)

y = valid["conversion"].to_numpy()
predictions = {
    "Same rate for everyone": np.full(len(valid), overall),
    "Campaign average": valid["campaign"].map(rate).fillna(overall).to_numpy(),
}

print("\n=== Results on days 21 to 24 ===")
for name, p in predictions.items():
    print(f"{name}: log loss {log_loss(y, p):.4f} | "
          f"PR-AUC {average_precision_score(y, p):.4f} | "
          f"average prediction {p.mean():.4f} | real rate {y.mean():.4f}")