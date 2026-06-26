# AI-Based Bus Occupancy Prediction and Route Suggestion System

A complete Flask web application for predicting bus occupancy, classifying crowd levels, recommending less crowded Jammu routes, storing prediction history, and visualizing transport analytics.

## Project Structure

```text
AI-Based Bus Occupancy Prediction and Route Suggestion System/
├── app.py
├── train_model.py
├── database.db
├── requirements.txt
├── README.md
├── dataset/
│   └── GTFS_Data.csv
├── models/
│   ├── random_forest.pkl
│   ├── linear_regression.pkl
│   ├── preprocessor.pkl
│   ├── best_model.json
│   ├── model_metrics.json
│   └── route_profiles.json
├── static/
│   ├── css/styles.css
│   ├── js/main.js
│   ├── js/dashboard.js
│   └── images/smart_bus.svg
└── templates/
    ├── base.html
    ├── index.html
    ├── prediction.html
    ├── dashboard.html
    ├── history.html
    └── error.html
```

## Dataset Usage

The application uses the uploaded `GTFS_Data.csv` file for preprocessing, feature engineering, model training, evaluation, route profiling, analytics, and prediction generation. No synthetic dataset is used.

Because the source data does not include direct occupancy values, `Occupancy_Percentage` is derived from:

- `Degree_of_congestion`
- `Number_of_trips`
- `speed`
- `SRI`
- travel time from the `time` column
- peak/non-peak travel period from `arrival_time`

Formula:

```text
Occupancy = 0.34*congestion_score
          + 0.16*inverse_speed_pressure
          + 0.13*number_of_trips_pressure
          + 0.11*SRI_pressure
          + 0.06*travel_time_pressure
          + 0.20*office_hour_score
          + 0.06*college_release_score
          - night/weekend relief
```

For office-hour rows, the processed dataset also applies a minimum realistic occupancy floor so morning and evening office travel cannot be incorrectly classified as low crowd.

The value is clipped to `3-100%` and classified as:

- Low: `0-40%`
- Medium: `41-70%`
- High: `71-100%`

The model training dataset and live Flask prediction apply time-demand calibration derived from public transport usage behavior:

- morning peak near `08:15`
- evening peak near `17:45`
- college/office release demand near `15:15`
- lower early-morning and late-night demand
- day-of-week demand differences
- route sensitivity based on congestion and trip frequency learned from the uploaded dataset profile

This keeps predictions visibly responsive when users change travel time while still using the trained model and real dataset-derived route profiles.

The enhanced derived dataset is saved as `dataset/Processed_GTFS_Occupancy.csv` and contains the original GTFS fields plus engineered time-demand features, `Occupancy_Percentage`, and `Crowd_Level`.

## Jammu Route Display Layer

The original GTFS data may not contain Jammu routes. The system trains on the uploaded dataset and maps the ten most representative real stop-pair profiles to Jammu display routes:

- R01: Jammu Bus Stand to MIET
- R02: Jammu Bus Stand to Gandhi Nagar
- R03: Jammu Bus Stand to Narwal
- R04: Jammu Bus Stand to Bantalab
- R05: Jammu Bus Stand to Talab Tillo
- R06: Jammu Bus Stand to Satwari
- R07: Jammu Bus Stand to Channi Himmat
- R08: Jammu Bus Stand to Janipur
- R09: Jammu Bus Stand to Nagrota
- R10: Jammu Bus Stand to Sidhra

This keeps training data real while making the user interface suitable for a Jammu-focused demonstration.

## Database Schema

SQLite database: `database.db`

### `prediction_history`

| Field | Type |
|---|---|
| id | INTEGER PRIMARY KEY AUTOINCREMENT |
| timestamp | TEXT |
| route | TEXT |
| source | TEXT |
| destination | TEXT |
| occupancy | REAL |
| crowd_level | TEXT |

### `analytics_summary`

| Field | Type |
|---|---|
| metric_name | TEXT PRIMARY KEY |
| metric_value | TEXT |

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Train Models

```bash
python train_model.py
```

This trains:

- Linear Regression
- Random Forest Regressor

It saves:

- `models/random_forest.pkl`
- `models/linear_regression.pkl`
- `models/preprocessor.pkl`
- model metrics and best-model metadata

## Run Application

```bash
python app.py
```

Open:

```text
http://127.0.0.1:5000
```

## Main Features

- Smart-city themed home page
- Occupancy prediction form
- Predicted occupancy percentage
- Low, Medium, High crowd badges
- Route recommendation text
- Three upcoming same-route bus suggestions for medium/high crowding
- Chart.js analytics dashboard
- SQLite prediction history
- Admin statistics panel
- Input validation and exception logging

## Pages for Report Screenshots

- Fig 4.1 Home Page: `/`
- Fig 4.2 Occupancy Prediction Result: `/predict` after form submission
- Fig 4.3 Route Suggestions: included on prediction result for medium/high occupancy
- Fig 4.4 Analytics Dashboard: `/dashboard`
- Fig 4.5 Prediction History: `/history`
