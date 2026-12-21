import sqlite3
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from src.config import DB_PATH, RANDOM_STATE, ROUTES, TYPES

END = datetime(2026, 12, 20)


def generate(days=120, fleet=220):
    rng = np.random.default_rng(RANDOM_STATE)
    names = list(ROUTES)
    vehicles, permits, payments, observations = [], [], [], []
    for i in range(fleet):
        plate = f"AFG-{1000 + i}"
        vtype = TYPES[i % 4]
        route = names[rng.integers(len(names))]
        vehicles.append((plate, vtype, f"REG-{5000 + i}"))
        if rng.random() > 0.04:
            expiry = END - timedelta(days=30) if rng.random() < 0.07 else END + timedelta(days=200)
            permits.append((plate, route, expiry.date().isoformat()))
        payments.append((plate, "unpaid" if rng.random() < 0.09 else "paid"))
        for d in range(days):
            day = END - timedelta(days=days - 1 - d)
            chance = 0.35 * {3: 1.6, 4: 0.6}.get(day.weekday(), 1) * (1 + d / days * 0.3)
            if rng.random() > chance:
                continue
            taken = names[rng.integers(len(names))] if rng.random() < 0.04 else route
            stops = ROUTES[taken]
            if rng.random() < 0.5:
                minutes = [m for _, m in stops][1:][::-1]
                stops = list(zip([s for s, _ in stops][::-1], [0] + minutes))
            time = day + timedelta(hours=int(rng.choice([5, 6, 7, 8, 9, 12])), minutes=int(rng.integers(60)))
            for checkpoint, expected in stops:
                factor = rng.uniform(1.7, 2.2) if rng.random() < 0.04 else rng.uniform(0.9, 1.15)
                time += timedelta(minutes=float(expected * factor))
                observations.append((plate, checkpoint, time.strftime("%Y-%m-%d %H:%M:%S")))
    points = sorted({s for stops in ROUTES.values() for s, _ in stops})
    tables = {
        "vehicles": pd.DataFrame(vehicles, columns=["plate", "vehicle_type", "registration"]),
        "checkpoints": pd.DataFrame({"checkpoint": points, "province": [
            {"Mazar-i-Sharif": "Balkh", "Pul-e-Khumri": "Baghlan", "Jalalabad": "Nangarhar"}.get(p, p) for p in points]}),
        "permits": pd.DataFrame(permits, columns=["plate", "route", "expiry"]),
        "payments": pd.DataFrame(payments, columns=["plate", "status"]),
        "observations": pd.DataFrame(observations, columns=["plate", "checkpoint", "time"]),
    }
    DB_PATH.parent.mkdir(exist_ok=True)
    with sqlite3.connect(DB_PATH) as con:
        for name, frame in tables.items():
            frame.to_sql(name, con, if_exists="replace", index=False)


def read(table):
    if not DB_PATH.exists():
        raise FileNotFoundError("Run python main.py first")
    with sqlite3.connect(DB_PATH) as con:
        return pd.read_sql(f"SELECT * FROM {table}", con)


def write(table, frame):
    with sqlite3.connect(DB_PATH) as con:
        frame.to_sql(table, con, if_exists="replace", index=False)


def add_observation(plate, checkpoint, time):
    if checkpoint not in set(read("checkpoints")["checkpoint"]):
        raise ValueError(f"Unknown checkpoint: {checkpoint}")
    with sqlite3.connect(DB_PATH) as con:
        if con.execute("SELECT 1 FROM observations WHERE plate = ? AND checkpoint = ? "
                       "AND ABS(strftime('%s', time) - strftime('%s', ?)) < 600",
                       (plate, checkpoint, time)).fetchone():
            return
        con.execute("INSERT INTO observations VALUES (?, ?, ?)", (plate, checkpoint, time))
