import numpy as np
import pandas as pd
from sklearn.ensemble import AdaBoostClassifier, BaggingClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
)
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .dataset import prepare
from .sequence import lstm


def folds(n):
    return TimeSeriesSplit(n_splits=4, test_size=n // 8, gap=1).split(np.arange(n))


def evaluate(df, seed=42, deep=True):
    features, y = prepare(df)
    x = features.to_numpy()
    truth = y.up.to_numpy()
    parts = []
    for fold, (train, test) in enumerate(folds(len(x)), 1):
        if y.target_time.iloc[train[-1]] >= features.index[test[0]]:
            raise ValueError("Overlapping target dates")
        if len(np.unique(truth[train])) < 2:
            raise ValueError("Training requires both classes")
        rows = y.iloc[test].copy()
        rows["fold"] = fold
        rows["train_rows"] = len(train)
        rows["last_label"] = y.target_time.iloc[train[-1]]
        rows["Majority"] = int(truth[train].mean() > 0.5)
        models = {
            "Logistic": make_pipeline(
                StandardScaler(), LogisticRegression(max_iter=500)
            ),
            "AdaBoost": AdaBoostClassifier(n_estimators=30, random_state=seed),
            "Bagging": BaggingClassifier(n_estimators=30, random_state=seed),
        }
        for name, model in models.items():
            rows[name] = model.fit(x[train], truth[train]).predict(x[test])
        rows["Persistence"] = rows.high
        ridge = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
        ridge.fit(x[train], y.high_change.to_numpy()[train])
        rows["Ridge"] = rows.close * (1 + ridge.predict(x[test]))
        if deep:
            rows["LSTM"] = lstm(x, y, train, test, seed)
        parts.append(rows)
    return pd.concat(parts).rename_axis("as_of")


def summary(rows):
    result = {
        "count": len(rows),
        "start": str(rows.index.min()),
        "end": str(rows.target_time.max()),
        "train": int(rows.train_rows.iloc[0]),
        "last_label": str(rows.last_label.iloc[0]),
        "classification": {},
        "regression": {},
    }
    for model in ("Majority", "Logistic", "AdaBoost", "Bagging"):
        result["classification"][model] = {
            "accuracy": accuracy_score(rows.up, rows[model]),
            "f1": f1_score(rows.up, rows[model], zero_division=0),
            "matrix": confusion_matrix(rows.up, rows[model], labels=[0, 1]).tolist(),
        }
    for model in ("Persistence", "Ridge", "LSTM"):
        if model in rows:
            result["regression"][model] = {
                "mae": mean_absolute_error(rows.next_high, rows[model]),
                "rmse": float(np.sqrt(((rows.next_high - rows[model]) ** 2).mean())),
            }
    return result
