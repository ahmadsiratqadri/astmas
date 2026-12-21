import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.pipeline import Pipeline

from src.config import MODEL_PATH, RANDOM_STATE, TARGET, TEST_DAYS
from src.preprocess import CATEGORIES, NUMBERS, demand_table, transformer


def split():
    table = demand_table()
    cut = np.sort(table["date"].unique())[-TEST_DAYS]
    return table[table["date"] < cut], table[table["date"] >= cut]


def train():
    data, _ = split()
    days = np.sort(data["date"].unique())
    folds = [(np.flatnonzero(data["date"].isin(days[a])), np.flatnonzero(data["date"].isin(days[b])))
             for a, b in TimeSeriesSplit(5).split(days)]
    models = {
        "Ridge": Ridge(),
        "RandomForest": RandomForestRegressor(n_estimators=100, min_samples_leaf=8, random_state=RANDOM_STATE),
        "HistGradientBoosting": HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, random_state=RANDOM_STATE)}
    scores, pipes = {}, {}
    for name, model in models.items():
        pipes[name] = Pipeline([("prepare", transformer()), ("model", model)])
        scores[name] = -cross_val_score(pipes[name], data[CATEGORIES + NUMBERS], data[TARGET], cv=folds,
                                        scoring="neg_root_mean_squared_error").mean()
        print(f"{name:22s} CV RMSE {scores[name]:.3f}")
    best = min(scores, key=scores.get)
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(pipes[best].fit(data[CATEGORIES + NUMBERS], data[TARGET]), MODEL_PATH)
    print("Best:", best)
