"""Print two real clicks from the test days as JSON, ready for the /predict page."""
import json

from data import CATEGORIES, load_clicks

clicks = load_clicks()
test = clicks[clicks["day"] >= 25]

for title, bought in [("This user BOUGHT later", 1), ("This user did NOT buy", 0)]:
    row = test[test["conversion"] == bought].sample(1, random_state=7).iloc[0]
    click = {name: int(row[name]) for name in CATEGORIES}
    click["cost"] = float(row["cost"])
    for name in ["hour", "earlier_ads", "earlier_clicks"]:
        click[name] = int(row[name])
    seconds = int(row["time_since_last_click"])
    click["seconds_since_last_click"] = seconds if seconds >= 0 else None
    print(f"\n=== {title} ===")
    print(json.dumps(click, indent=2))