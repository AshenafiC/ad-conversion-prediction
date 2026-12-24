"""Open the sealed test days (25 to 31) ONCE and measure the final model."""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, log_loss

from data import FEATURES, encode_categories, load_clicks, split_by_time
from model import train_model

LAST_TRAIN_DAY = 24
CUTOFF = LAST_TRAIN_DAY * 86400  # we pretend that today is the end of day 24

train, valid, test = split_by_time(load_clicks())
train = pd.concat([train, valid], ignore_index=True)
encode_categories(train, test)
known = ((train["conversion"] == 1) & (train["conversion_timestamp"] < CUTOFF)).astype(int)

scores = {"Random choice": np.random.default_rng(42).random(len(test))}

# Baseline: campaign average, from the same known sales as the models.
overall = known.mean()
stats = known.groupby(train["campaign"]).agg(["sum", "count"])
rate = (stats["sum"] + 100 * overall) / (stats["count"] + 100)
scores["Campaign average"] = test["campaign"].map(rate).fillna(overall).to_numpy()

# Model B: ignores the late sales problem.
model = train_model(train[FEATURES], known)
scores["LightGBM, no correction"] = model.predict_proba(test[FEATURES])[:, 1]

# Model C: our final choice, made on the validation days.
train["click_age"] = LAST_TRAIN_DAY - train["day"]
test["click_age"] = LAST_TRAIN_DAY - 1
with_age = FEATURES + ["click_age"]
model = train_model(train[with_age], known)
final = model.predict_proba(test[with_age])[:, 1]
scores["LightGBM + click age (final)"] = final

y = test["conversion"].to_numpy()
print(f"=== 1. Test days 25 to 31: {len(test):,} clicks, real rate {y.mean():.4f} ===")
for name, p in scores.items():
    if name != "Random choice":
        print(f"{name}: log loss {log_loss(y, p):.4f} | "
              f"PR-AUC {average_precision_score(y, p):.4f} | "
              f"average prediction {p.mean():.4f}")

print("\n=== 2. Same budget: follow up only the best 20% of clicks ===")
sale_ids = test["conversion_id"].to_numpy()
all_sales = len(np.unique(sale_ids[y == 1]))
for name, p in scores.items():
    best = np.argsort(-p, kind="stable")[: len(test) // 5]
    found = len(np.unique(sale_ids[best][y[best] == 1]))  # each sale counts once
    print(f"{name}: {found:,} of {all_sales:,} sales ({100 * found / all_sales:.1f}%)")

result = test.assign(predicted=final)
result["group"] = pd.qcut(result["predicted"].rank(method="first"), 5,
                          labels=["1 lowest", "2", "3", "4", "5 highest"])
print("\n=== 3. Can we trust the probabilities? (%) ===")
table = result.groupby("group", observed=True)[["predicted", "conversion"]].mean() * 100
print(table.rename(columns={"conversion": "real"}).round(2).to_string())

print("\n=== 4. The five largest campaigns (%) ===")
largest = result.loc[result["campaign"] > 0, "campaign"].value_counts().head(5).index
table = result[result["campaign"].isin(largest)].groupby("campaign").agg(
    clicks=("day", "size"), predicted=("predicted", "mean"), real=("conversion", "mean"))
table[["predicted", "real"]] *= 100
print(table.sort_values("clicks", ascending=False).round(2).to_string())