"""Small API: send one click, get the probability that it leads to a sale."""
import json
import math
from pathlib import Path

import lightgbm as lgb
import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field

MODEL_DIR = Path(__file__).resolve().parent.parent / "model"
info = json.loads((MODEL_DIR / "info.json").read_text())
model = lgb.Booster(model_file=str(MODEL_DIR / "lightgbm.txt"))
app = FastAPI(title="Ad conversion prediction")


class Click(BaseModel):
    # "forbid" rejects any unknown field, so nobody can send a leaked column.
    model_config = ConfigDict(extra="forbid")

    campaign: int
    cat1: int
    cat2: int
    cat3: int
    cat4: int
    cat5: int
    cat6: int
    cat7: int
    cat8: int
    cat9: int
    cost: float = Field(ge=0)
    hour: int = Field(ge=0, le=23)
    earlier_ads: int = Field(ge=0)
    earlier_clicks: int = Field(ge=0)
    seconds_since_last_click: int | None = Field(default=None, ge=0)


@app.get("/health")
def health():
    return {"status": "ok", "model_version": info["version"]}


@app.post("/predict")
def predict(click: Click):
    row = click.model_dump()
    seconds = row.pop("seconds_since_last_click")
    row["clicked_before"] = int(seconds is not None)
    row["log_since_last_click"] = math.log1p(seconds or 0)
    row["click_age"] = info["oldest_click_age"]
    for col, codes in info["codes"].items():
        row[col] = codes.get(str(row[col]), 0)  # 0 = rare or never seen
    values = np.array([[row[name] for name in info["features"]]], dtype=float)
    return {
        "sale_probability": round(float(model.predict(values)[0]), 4),
        "known_campaign": row["campaign"] != 0,
        "model_version": info["version"],
    }