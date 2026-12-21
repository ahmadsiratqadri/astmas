import pandas as pd

from src.config import DELAY_FACTOR, ROUTES
from src.data_loader import read, write

SEGMENTS = {frozenset((a, b)): m for stops in ROUTES.values() for (a, _), (b, m) in zip(stops, stops[1:])}


def journeys():
    obs = read("observations")
    obs["time"] = pd.to_datetime(obs["time"])
    obs = obs.sort_values(["plate", "time"])
    ids, number, previous, seen = [], 0, None, set()
    for plate, checkpoint, time in obs[["plate", "checkpoint", "time"]].itertuples(index=False):
        if previous is None or plate != previous[0] or checkpoint in seen or (
                (time - previous[2]).total_seconds() / 60
                > max(360, 2.5 * SEGMENTS.get(frozenset((previous[1], checkpoint)), 0))):
            number, seen = number + 1, set()
        ids.append(number)
        seen.add(checkpoint)
        previous = (plate, checkpoint, time)
    obs["journey"] = ids
    trips = obs.groupby("journey").agg(
        plate=("plate", "first"), start=("time", "first"), end=("time", "last"),
        origin=("checkpoint", "first"), destination=("checkpoint", "last"),
        observed=("checkpoint", " → ".join))
    trips["minutes"] = (trips["end"] - trips["start"]).dt.total_seconds() / 60
    return obs, trips.reset_index()


def delays():
    obs, _ = journeys()
    group = obs.groupby("journey")
    obs["previous"] = group["checkpoint"].shift()
    obs["actual"] = group["time"].diff().dt.total_seconds() / 60
    legs = obs.dropna(subset=["previous"]).copy()
    legs["expected"] = [SEGMENTS.get(frozenset((a, b))) for a, b in zip(legs["previous"], legs["checkpoint"])]
    late = legs[legs["actual"] > legs["expected"] * DELAY_FACTOR].copy()
    late["repeat_count"] = late.groupby("plate")["plate"].transform("size")
    return late[["plate", "previous", "checkpoint", "time", "expected", "actual", "repeat_count"]]


def route_alerts():
    _, trips = journeys()
    merged = trips.merge(read("permits"), on="plate")
    outside = [any(s not in {n for n, _ in ROUTES[r]} for s in o.split(" → "))
               for r, o in zip(merged["route"], merged["observed"])]
    return merged.loc[outside, ["plate", "start", "route", "observed"]].rename(columns={"route": "authorized"})


def compliance():
    seen = read("observations")[["plate"]].drop_duplicates()
    table = read("vehicles").merge(seen, how="outer").merge(read("permits"), on="plate", how="left").merge(read("payments"), on="plate", how="left")
    last = pd.to_datetime(read("observations")["time"]).max()
    table["unregistered"] = table["vehicle_type"].isna()
    table["no_permit"] = table["route"].isna()
    table["expired_permit"] = pd.to_datetime(table["expiry"]) < last
    table["unpaid"] = table["status"] == "unpaid"
    return table[table[["unregistered", "no_permit", "expired_permit", "unpaid"]].any(axis=1)]


def save():
    write("journeys", journeys()[1])
    write("delay_alerts", delays())
    write("route_alerts", route_alerts())
    write("permit_alerts", compliance())
