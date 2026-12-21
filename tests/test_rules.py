import pandas as pd
import pytest

from src import data_loader, rules


@pytest.fixture(autouse=True)
def database(tmp_path, monkeypatch):
    monkeypatch.setattr(data_loader, "DB_PATH", tmp_path / "test.db")
    data_loader.write("vehicles", pd.DataFrame([("A", "Taxi", "1")], columns=["plate", "vehicle_type", "registration"]))
    data_loader.write("permits", pd.DataFrame([("A", "Kabul-Ghazni", "2030-01-01")], columns=["plate", "route", "expiry"]))
    data_loader.write("payments", pd.DataFrame([("A", "paid")], columns=["plate", "status"]))
    data_loader.write("checkpoints", pd.DataFrame({"checkpoint": ["Kabul", "Ghazni", "Kandahar", "Herat"]}))
    data_loader.write("observations", pd.DataFrame([
        ("A", "Kandahar", "2026-12-01 06:00:00"), ("A", "Herat", "2026-12-01 14:00:00"),
        ("X", "Kabul", "2026-12-01 06:00:00")], columns=["plate", "checkpoint", "time"]))


def test_long_leg_stays_one_journey():
    assert len(rules.journeys()[1].query("plate == 'A'")) == 1


def test_unregistered_plate_is_flagged():
    assert bool(rules.compliance().set_index("plate").loc["X", "unregistered"])


def test_route_deviation():
    assert list(rules.route_alerts()["plate"]) == ["A"]


def test_duplicate_and_unknown_observations():
    data_loader.add_observation("X", "Kabul", "2026-12-01 06:05:00")
    assert len(data_loader.read("observations")) == 3
    with pytest.raises(ValueError):
        data_loader.add_observation("X", "Nowhere", "2026-12-01 07:00:00")
