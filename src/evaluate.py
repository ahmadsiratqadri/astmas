import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

from src.config import METRICS_PATH, MODEL_PATH, PLOT_PATH
from src.preprocess import CATEGORIES, NUMBERS
from src.train import split


def evaluate():
    data, test = split()
    predicted = joblib.load(MODEL_PATH).predict(test[CATEGORIES + NUMBERS])
    baseline = [data["trips"].mean()] * len(test)
    metrics = {"rmse": root_mean_squared_error(test["trips"], predicted),
               "mae": mean_absolute_error(test["trips"], predicted),
               "r2": r2_score(test["trips"], predicted),
               "mean_baseline_rmse": root_mean_squared_error(test["trips"], baseline)}
    METRICS_PATH.parent.mkdir(exist_ok=True)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))
    daily = test.assign(predicted=predicted).groupby("date")[["trips", "predicted"]].sum()
    daily.plot(figsize=(9, 4), title="Daily trips: actual vs predicted")
    plt.tight_layout()
    plt.savefig(PLOT_PATH)
    print(json.dumps(metrics, indent=2))
