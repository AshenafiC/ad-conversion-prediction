from pathlib import Path

import pytest

if not Path("model/info.json").exists():
    pytest.skip("Run src/save_model.py first", allow_module_level=True)

from fastapi.testclient import TestClient

from api import app

client = TestClient(app)
CLICK = {"campaign": 1, **{f"cat{i}": 1 for i in range(1, 10)}, "cost": 0.0001,
         "hour": 14, "earlier_ads": 3, "earlier_clicks": 1,
         "seconds_since_last_click": 3600}


def test_answer_is_a_probability():
    answer = client.post("/predict", json=CLICK)
    assert answer.status_code == 200
    assert 0 <= answer.json()["sale_probability"] <= 1


def test_new_campaign_does_not_crash():
    answer = client.post("/predict", json={**CLICK, "campaign": -999})
    assert answer.status_code == 200
    assert answer.json()["known_campaign"] is False


def test_leaked_column_is_rejected():
    assert client.post("/predict", json={**CLICK, "click_pos": 0}).status_code == 422


def test_impossible_hour_is_rejected():
    assert client.post("/predict", json={**CLICK, "hour": 25}).status_code == 422