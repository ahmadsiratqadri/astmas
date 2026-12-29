# ASTMAS: Afghanistan Smart Transport Monitoring & Analytics System

Tracks vehicles across checkpoints, flags route, delay, permit and payment issues, and forecasts transport demand.

## Quickstart
```
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
python -m pytest
python main.py
ASTMAS_PASSWORD=choose-one streamlit run app.py
```
Windows PowerShell: activate with `.venv\Scripts\activate`, then `$env:ASTMAS_PASSWORD="choose-one"` and `streamlit run app.py`.

`python main.py --reset` regenerates the sample data and erases stored observations.

## Docker
```
docker build -t astmas .
docker run -p 8501:8501 -e ASTMAS_PASSWORD=choose-one astmas
```

## Plate recognition
```
pip install -r requirements-vision.txt
python -m src.vision car.jpg Kabul
```
Uses a pretrained YOLOv8 vehicle detector and EasyOCR (Latin characters and digits).

## Structure
`src/` data, rules, preprocessing, training, evaluation, prediction and vision. `app.py` dashboard. `main.py` pipeline.

## Results on synthetic data
| Metric | Value |
|---|---|
| Test RMSE (last 21 days) | 1.27 |
| Test MAE | 0.89 |
| Test R2 | 0.50 |
| Mean baseline RMSE | 1.82 |

Hourly estimates apply each route's historical departure-hour shares to the daily forecast.

## Limitations
- All data is synthetic, so the results do not describe real Afghan traffic.
- Plate recognition has not been validated on Afghan plates or scripts.
- Forecasts count vehicle trips, not passengers.
- Alerts need human investigation.

## Future work
Trained Afghan plate model, real checkpoint data, user accounts with roles, a PostgreSQL server, HTTPS and audit logs.

## Author
**Ahmad Sirat Qadri**

Jahan institute of higher education

ahmadsiratqadri@gmail.com

