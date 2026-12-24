"""Train the final model exactly as it was tested, and save it for the API."""
import json
from pathlib import Path

from data import FEATURES, encode_categories, load_clicks
from model import train_model

LAST_TRAIN_DAY = 24
OUT = Path("model")

clicks = load_clicks()
train = clicks[clicks["day"] <= LAST_TRAIN_DAY].copy()
codes = encode_categories(train)
known = ((train["conversion"] == 1)
         & (train["conversion_timestamp"] < LAST_TRAIN_DAY * 86400)).astype(int)
train["click_age"] = LAST_TRAIN_DAY - train["day"]
features = FEATURES + ["click_age"]
model = train_model(train[features], known)

OUT.mkdir(exist_ok=True)
model.booster_.save_model(OUT / "lightgbm.txt")
info = {"version": "1.0", "features": features, "codes": codes,
        "oldest_click_age": LAST_TRAIN_DAY - 1}
(OUT / "info.json").write_text(json.dumps(info))
print("Saved the model. Example campaign to try:", next(iter(codes["campaign"])))