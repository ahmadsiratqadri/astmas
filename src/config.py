from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "astmas.db"
MODEL_PATH = ROOT / "models" / "demand.joblib"
METRICS_PATH = ROOT / "reports" / "metrics.json"
PLOT_PATH = ROOT / "reports" / "evaluation_plot.png"
RANDOM_STATE = 42
TEST_DAYS = 21
DELAY_FACTOR = 1.5
TARGET = "trips"

ROUTES = {
    "Kabul-Ghazni": [("Kabul", 0), ("Ghazni", 150)],
    "Kabul-Kandahar": [("Kabul", 0), ("Ghazni", 150), ("Kandahar", 330)],
    "Kabul-Jalalabad": [("Kabul", 0), ("Jalalabad", 180)],
    "Kabul-Mazar": [("Kabul", 0), ("Pul-e-Khumri", 240), ("Mazar-i-Sharif", 210)],
    "Kandahar-Herat": [("Kandahar", 0), ("Herat", 480)],
}
COORDINATES = {"Kabul": (34.53, 69.17), "Ghazni": (33.55, 68.42), "Kandahar": (31.61, 65.71),
               "Jalalabad": (34.43, 70.45), "Pul-e-Khumri": (35.95, 68.70),
               "Mazar-i-Sharif": (36.71, 67.11), "Herat": (34.35, 62.20)}
TYPES = ["Taxi", "Car", "Bus", "Truck"]
