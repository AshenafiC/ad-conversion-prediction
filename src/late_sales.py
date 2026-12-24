"""What happens when recent clicks have sales that we cannot see yet?"""
from sklearn.metrics import average_precision_score, log_loss

from data import FEATURES, encode_categories, load_clicks, split_by_time
from model import train_model

LAST_TRAIN_DAY = 20
CUTOFF = LAST_TRAIN_DAY * 86400  # the last second of day 20

train, valid, _ = split_by_time(load_clicks())
encode_categories(train, valid)

# A sale is known on day 20 only if it happened before the cutoff.
known = ((train["conversion"] == 1) & (train["conversion_timestamp"] < CUTOFF)).astype(int)

print("=== Conversion rate in the training days (%) ===")
view = train.assign(final=train["conversion"], known_on_day_20=known)
table = view.groupby("day")[["final", "known_on_day_20"]].mean() * 100
print(table.loc[[1, 5, 10, 15, 18, 19, 20]].round(2).to_string())
missing = 1 - known.sum() / train["conversion"].sum()
print(f"Sales rows we cannot see yet on day 20: {100 * missing:.1f}%")

y = valid["conversion"]


def report(name, p):
    print(f"{name}: log loss {log_loss(y, p):.4f} | "
          f"PR-AUC {average_precision_score(y, p):.4f} | "
          f"average prediction {p.mean():.4f} | real rate {y.mean():.4f}")


print("\n=== Results on days 21 to 24 ===")

# A. Uses sales from the future. Not possible in real life.
model = train_model(train[FEATURES], train["conversion"])
report("A. All final sales (impossible in real life)",
       model.predict_proba(valid[FEATURES])[:, 1])

# B. Honest labels, but late sales are treated as 'no sale'.
model = train_model(train[FEATURES], known)
report("B. Only sales known on day 20", model.predict_proba(valid[FEATURES])[:, 1])

# C. Same labels, but the model also learns how old each click is.
#    To predict, we ask: what if this click were as old as our oldest ones?
train["click_age"] = LAST_TRAIN_DAY - train["day"]
valid["click_age"] = LAST_TRAIN_DAY - 1
with_age = FEATURES + ["click_age"]
model = train_model(train[with_age], known)
report("C. Known sales + age of the click", model.predict_proba(valid[with_age])[:, 1])