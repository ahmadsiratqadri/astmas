import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data_loader import read
from src.rules import journeys

CATEGORIES = ["route", "vehicle_type", "weekday"]
NUMBERS = ["day_index"]


def add_calendar(frame, start):
    frame["weekday"] = frame["date"].dt.day_name()
    frame["day_index"] = (frame["date"] - start).dt.days
    return frame


def demand_table():
    _, trips = journeys()
    trips = trips.merge(read("vehicles"), on="plate")
    trips["route"] = [" → ".join(p) for p in zip(trips["origin"], trips["destination"])]
    trips["date"] = trips["start"].dt.normalize()
    index = pd.MultiIndex.from_product(
        [pd.date_range(trips["date"].min(), trips["date"].max()),
         sorted(trips["route"].unique()), sorted(trips["vehicle_type"].unique())],
        names=["date", "route", "vehicle_type"])
    table = trips.groupby(["date", "route", "vehicle_type"]).size().reindex(index, fill_value=0).rename("trips").reset_index()
    return add_calendar(table, table["date"].min())


def transformer():
    return ColumnTransformer([
        ("categories", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORIES),
        ("numbers", StandardScaler(), NUMBERS)])
