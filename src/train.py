"""Train two real models and compare them with the campaign baseline."""
import time

import lightgbm as lgb
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from data import CATEGORIES, FEATURES, LEAKED, NUMBERS, load_clicks, split_by_time
from data import encode_categories

assert not set(FEATURES) & set(LEAKED), "A leaked column is in the features!"

train, valid, _ = split_by_time(load_clicks())  # the test days stay closed
encode_categories(train, valid)
X_train, y_train = train[FEATURES], train["conversion"]
X_valid, y_valid = valid[FEATURES], valid["conversion"]


def report(name, p, started):
    print(f"{name}: log loss {log_loss(y_valid, p):.4f} | "
          f"PR-AUC {average_precision_score(y_valid, p):.4f} | "
          f"average prediction {p.mean():.4f} | real rate {y_valid.mean():.4f} | "
          f"{time.time() - started:.0f} seconds")


print("=== Results on days 21 to 24 ===")
print("Campaign average (Step 3): log loss 0.3487 | PR-AUC 0.3496")

start = time.time()
logistic = make_pipeline(
    ColumnTransformer([
        ("categories", OneHotEncoder(handle_unknown="ignore"), CATEGORIES),
        ("numbers", StandardScaler(), NUMBERS),
    ]),
    LogisticRegression(C=0.1, max_iter=500),
)
logistic.fit(X_train, y_train)
report("Logistic regression", logistic.predict_proba(X_valid)[:, 1], start)

start = time.time()
model = lgb.LGBMClassifier(
    n_estimators=2000, learning_rate=0.05, num_leaves=63, min_child_samples=200,
    cat_smooth=50, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
    random_state=42, verbose=-1,
)
model.fit(
    X_train, y_train, eval_set=[(X_valid, y_valid)], eval_metric="binary_logloss",
    categorical_feature=CATEGORIES, callbacks=[lgb.early_stopping(50, verbose=False)],
)
report("LightGBM", model.predict_proba(X_valid)[:, 1], start)
print(f"Trees used: {model.best_iteration_}")

gain = pd.Series(model.booster_.feature_importance("gain"), index=FEATURES)
print("\n=== What LightGBM uses most (% of total gain) ===")
print((100 * gain / gain.sum()).sort_values(ascending=False).head(8).round(1).to_string())