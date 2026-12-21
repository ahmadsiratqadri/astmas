import joblib
import pandas as pd

from src.config import MODEL_PATH
from src.preprocess import CATEGORIES, NUMBERS, add_calendar, demand_table
from src.rules import journeys


def forecast(days=14):
    history = demand_table()
    dates = pd.date_range(history["date"].max() + pd.Timedelta(days=1), periods=days)
    pairs = history[["route", "vehicle_type"]].drop_duplicates()
    future = add_calendar(pairs.merge(pd.DataFrame({"date": dates}), how="cross"), history["date"].min())
    future["predicted_trips"] = joblib.load(MODEL_PATH).predict(future[CATEGORIES + NUMBERS]).clip(0)
    return future[["date", "weekday", "route", "vehicle_type", "predicted_trips"]]


def hourly(data):
    _, trips = journeys()
    trips["route"] = trips["origin"] + " → " + trips["destination"]
    share = pd.crosstab(trips["route"], trips["start"].dt.hour, normalize="index")
    totals = data.groupby("route")["predicted_trips"].mean()
    return share.mul(totals, axis=0).dropna().T


if __name__ == "__main__":
    print(forecast().to_string(index=False))
