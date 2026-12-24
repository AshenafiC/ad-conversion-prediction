"""One place for the LightGBM settings, so every script uses the same model."""
import lightgbm as lgb

from data import CATEGORIES


def train_model(X, y, trees=246):
    """246 trees was the best number on the validation days in Step 4."""
    model = lgb.LGBMClassifier(
        n_estimators=trees, learning_rate=0.05, num_leaves=63, min_child_samples=200,
        cat_smooth=50, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
        random_state=42, verbose=-1,
    )
    return model.fit(X, y, categorical_feature=CATEGORIES)