import json
import logging
import math
import re
import sqlite3
from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, flash, g, redirect, render_template, request, url_for

from train_model import DAY_NAMES, FEATURE_COLUMNS, train_all, travel_period_from_hour


BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
DATABASE_PATH = BASE_DIR / "database.db"

ROUTE_IDS = [f"R{number:02d}" for number in range(1, 11)]
TIME_PATTERN = re.compile(r"^([01]\d|2[0-3]):([0-5]\d)$")

logging.basicConfig(
    filename=BASE_DIR / "app.log",
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
LOGGER = logging.getLogger("bus_occupancy_app")

app = Flask(__name__)
app.config.update(
    SECRET_KEY="change-this-secret-key-for-deployment",
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
    MAX_CONTENT_LENGTH=1 * 1024 * 1024,
)


def required_artifacts_exist() -> bool:
    required = [
        MODELS_DIR / "random_forest.pkl",
        MODELS_DIR / "linear_regression.pkl",
        MODELS_DIR / "preprocessor.pkl",
        MODELS_DIR / "best_model.json",
        MODELS_DIR / "model_metrics.json",
        MODELS_DIR / "route_profiles.json",
    ]
    return all(path.exists() for path in required)


def ensure_artifacts() -> None:
    if not required_artifacts_exist():
        LOGGER.info("Model artifacts missing. Training models before startup.")
        train_all()


def get_db():
    if "db" not in g:
        g.db = sqlite3.connect(DATABASE_PATH)
        g.db.row_factory = sqlite3.Row
    return g.db


@app.teardown_appcontext
def close_db(_exception):
    db = g.pop("db", None)
    if db is not None:
        db.close()


def init_db() -> None:
    with sqlite3.connect(DATABASE_PATH) as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS prediction_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                route TEXT NOT NULL,
                source TEXT NOT NULL,
                destination TEXT NOT NULL,
                occupancy REAL NOT NULL,
                crowd_level TEXT NOT NULL
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS analytics_summary (
                metric_name TEXT PRIMARY KEY,
                metric_value TEXT NOT NULL
            )
            """
        )
        connection.commit()


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_model_assets() -> dict:
    ensure_artifacts()
    best_info = load_json(MODELS_DIR / "best_model.json")
    metrics = load_json(MODELS_DIR / "model_metrics.json")
    profiles = load_json(MODELS_DIR / "route_profiles.json")
    preprocessor = joblib.load(MODELS_DIR / "preprocessor.pkl")
    if best_info["best_model"] == "Random Forest Regressor":
        model = joblib.load(MODELS_DIR / "random_forest.pkl")
    else:
        model = joblib.load(MODELS_DIR / "linear_regression.pkl")
    return {
        "best_info": best_info,
        "metrics": metrics,
        "profiles": profiles,
        "preprocessor": preprocessor,
        "model": model,
    }


ASSETS = load_model_assets()
init_db()


def parse_time_to_minutes(value: str) -> int:
    match = TIME_PATTERN.match(value or "")
    if not match:
        raise ValueError("Travel time must be in HH:MM format.")
    return int(match.group(1)) * 60 + int(match.group(2))


def crowd_level(occupancy: float) -> str:
    if occupancy <= 40:
        return "Low"
    if occupancy <= 70:
        return "Medium"
    return "High"


def recommendation_for(level: str, occupancy: float) -> str:
    if level == "Low":
        return "Recommended for comfortable travel. Seats are likely to be available."
    if level == "Medium":
        return "Moderate crowd expected. Waiting for the next bus on this route may offer better comfort."
    return "High crowd expected. Check the next buses on the same route or shift to a non-peak time."


def congestion_score(label: str) -> float:
    scores = {
        "very smooth": 12.0,
        "smooth": 28.0,
        "mild congestion": 56.0,
        "heavy congestion": 86.0,
    }
    return scores.get(str(label).strip().lower(), 45.0)


def time_demand_adjustment(route_id: str, day_name: str, travel_time: str) -> float:
    minutes = parse_time_to_minutes(travel_time)
    hour_value = minutes / 60
    profile = ASSETS["profiles"][route_id]

    morning_peak = math.exp(-((hour_value - 8.25) ** 2) / (2 * 1.05**2))
    evening_peak = math.exp(-((hour_value - 17.75) ** 2) / (2 * 1.15**2))
    college_release = math.exp(-((hour_value - 15.25) ** 2) / (2 * 1.4**2))
    early_relief = math.exp(-((hour_value - 5.5) ** 2) / (2 * 1.2**2))
    late_relief = math.exp(-((hour_value - 21.25) ** 2) / (2 * 1.15**2))

    day_adjustment = {
        "Monday": 1.6,
        "Tuesday": 0.8,
        "Wednesday": 0.6,
        "Thursday": 0.9,
        "Friday": 2.1,
        "Saturday": -2.6,
        "Sunday": -5.0,
    }.get(day_name, 0.0)

    congestion_factor = congestion_score(profile["Degree_of_congestion"]) / 100
    service_factor = min(float(profile["Number_of_trips"]) / 80, 1.0)
    route_sensitivity = 0.82 + (0.36 * congestion_factor) + (0.22 * service_factor)

    adjustment = (
        -5.2
        + 14.0 * morning_peak
        + 13.0 * evening_peak
        + 3.2 * college_release
        - 2.4 * early_relief
        - 4.8 * late_relief
        + day_adjustment
    )
    return max(-13.0, min(16.0, adjustment * route_sensitivity))


def comfort_level(occupancy: float) -> str:
    if occupancy <= 40:
        return "Excellent"
    if occupancy <= 70:
        return "Moderate"
    return "Limited"


def add_minutes_to_time(time_value: str, minutes_to_add: int) -> str:
    minutes = (parse_time_to_minutes(time_value) + minutes_to_add) % (24 * 60)
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def route_headway_minutes(route_id: str) -> int:
    profile = ASSETS["profiles"][route_id]
    trips = max(float(profile.get("Number_of_trips", 9)), 1.0)
    frequency_pressure = min(trips / 80, 1.0)
    headway = 22 - (frequency_pressure * 10)
    return int(max(10, min(24, round(headway))))


def spread_load_for_next_bus(occupancy: float, bus_index: int, wait_minutes: int) -> float:
    relief = (bus_index * 3.8) + min(wait_minutes / 18, 2.0)
    if occupancy >= 85:
        relief += bus_index * 1.2
    return round(max(3.0, min(100.0, occupancy - relief)), 2)


def make_feature_row(route_id: str, day_name: str, travel_time: str) -> pd.DataFrame:
    profiles = ASSETS["profiles"]
    if route_id not in profiles:
        raise ValueError("Invalid route number selected.")
    if day_name not in DAY_NAMES:
        raise ValueError("Invalid day of week selected.")

    minutes = parse_time_to_minutes(travel_time)
    hour = minutes // 60
    hour_float = minutes / 60
    morning_peak_score = math.exp(-((hour_float - 8.5) ** 2) / (2 * 1.15**2)) * 100
    evening_peak_score = math.exp(-((hour_float - 17.5) ** 2) / (2 * 1.20**2)) * 100
    college_release_score = math.exp(-((hour_float - 15.25) ** 2) / (2 * 1.45**2)) * 100
    office_hour_score = max(morning_peak_score, evening_peak_score)
    profile = profiles[route_id]
    is_peak = int(7 <= hour <= 10 or 17 <= hour <= 20)
    period = travel_period_from_hour(pd.Series([hour])).iloc[0]

    row = {
        "speed": profile["speed"],
        "Number_of_trips": profile["Number_of_trips"],
        "SRI": profile["SRI"],
        "time_hours": profile["time_hours"],
        "arrival_minutes": minutes,
        "hour": hour,
        "day_code": DAY_NAMES.index(day_name),
        "is_peak": is_peak,
        "morning_peak_score": morning_peak_score,
        "evening_peak_score": evening_peak_score,
        "office_hour_score": office_hour_score,
        "college_release_score": college_release_score,
        "stop_id_from": profile["representative_stop_id_from"],
        "stop_id_to": profile["representative_stop_id_to"],
        "trip_route_code": profile["trip_route_code"],
        "Degree_of_congestion": profile["Degree_of_congestion"],
        "travel_period": period,
    }
    return pd.DataFrame([row], columns=FEATURE_COLUMNS)


def predict_occupancy(route_id: str, day_name: str, travel_time: str) -> dict:
    feature_row = make_feature_row(route_id, day_name, travel_time)
    transformed = ASSETS["preprocessor"].transform(feature_row)
    raw_prediction = float(ASSETS["model"].predict(transformed)[0])
    adjusted_prediction = raw_prediction + time_demand_adjustment(route_id, day_name, travel_time)
    occupancy = round(max(3.0, min(100.0, adjusted_prediction)), 2)
    level = crowd_level(occupancy)
    profile = ASSETS["profiles"][route_id]
    return {
        "route_id": route_id,
        "route": profile["route_name"],
        "source": profile["source"],
        "destination": profile["destination"],
        "occupancy": occupancy,
        "crowd_level": level,
        "recommendation": recommendation_for(level, occupancy),
        "comfort": comfort_level(occupancy),
    }


def get_route_options() -> list:
    return [ASSETS["profiles"][route_id] for route_id in ROUTE_IDS if route_id in ASSETS["profiles"]]


def save_prediction(prediction: dict) -> None:
    db = get_db()
    db.execute(
        """
        INSERT INTO prediction_history
        (timestamp, route, source, destination, occupancy, crowd_level)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            prediction["route"],
            prediction["source"],
            prediction["destination"],
            prediction["occupancy"],
            prediction["crowd_level"],
        ),
    )
    db.commit()
    refresh_analytics_summary()


def refresh_analytics_summary() -> None:
    db = get_db()
    rows = db.execute(
        "SELECT route, AVG(occupancy) AS avg_occupancy FROM prediction_history GROUP BY route"
    ).fetchall()
    total = db.execute("SELECT COUNT(*) AS total FROM prediction_history").fetchone()["total"]
    avg_row = db.execute("SELECT AVG(occupancy) AS avg_value FROM prediction_history").fetchone()
    avg_value = avg_row["avg_value"] if avg_row and avg_row["avg_value"] is not None else 0
    highest = max(rows, key=lambda row: row["avg_occupancy"])["route"] if rows else "No predictions yet"
    lowest = min(rows, key=lambda row: row["avg_occupancy"])["route"] if rows else "No predictions yet"
    metrics = {
        "Total Predictions": str(total),
        "Average Occupancy": f"{avg_value:.2f}%",
        "Highest Occupancy Route": highest,
        "Lowest Occupancy Route": lowest,
        "Best Performing ML Model": ASSETS["best_info"]["best_model"],
        "Best Model RMSE": str(ASSETS["best_info"]["rmse"]),
        "Best Model R2": str(ASSETS["best_info"]["r2"]),
    }
    for key, value in metrics.items():
        db.execute(
            """
            INSERT INTO analytics_summary(metric_name, metric_value)
            VALUES(?, ?)
            ON CONFLICT(metric_name) DO UPDATE SET metric_value=excluded.metric_value
            """,
            (key, value),
        )
    db.commit()


def route_suggestions(current_route: str, day_name: str, travel_time: str) -> list:
    headway = route_headway_minutes(current_route)
    suggestions = []
    profile = ASSETS["profiles"][current_route]
    for index in range(1, 4):
        wait_minutes = headway * index
        bus_time = add_minutes_to_time(travel_time, wait_minutes)
        prediction = predict_occupancy(current_route, day_name, bus_time)
        occupancy = spread_load_for_next_bus(prediction["occupancy"], index, wait_minutes)
        level = crowd_level(occupancy)
        suggestions.append(
            {
                "bus_label": f"Upcoming Bus {index}",
                "route": profile["route_name"],
                "arrival_time": bus_time,
                "wait_minutes": wait_minutes,
                "occupancy": occupancy,
                "crowd_level": level,
                "comfort": comfort_level(occupancy),
            }
        )
    return suggestions


def validation_error(message: str):
    flash(message, "danger")
    return redirect(url_for("home"))


@app.route("/", methods=["GET"])
def home():
    stats = {
        "routes": len(get_route_options()),
        "records": ASSETS["best_info"].get("dataset_rows", 0),
        "best_model": ASSETS["best_info"]["best_model"],
        "average_target": ASSETS["best_info"].get("target_mean", 0),
    }
    return render_template(
        "index.html",
        routes=get_route_options(),
        days=DAY_NAMES,
        stats=stats,
        page_title="Home",
    )


@app.route("/predict", methods=["POST"])
def predict():
    try:
        route_id = request.form.get("route", "").strip().upper()
        day_name = request.form.get("day", "").strip()
        travel_time = request.form.get("travel_time", "").strip()
        source = request.form.get("source", "").strip()
        destination = request.form.get("destination", "").strip()

        if route_id not in ASSETS["profiles"]:
            return validation_error("Please select a valid Jammu route.")
        profile = ASSETS["profiles"][route_id]
        if source != profile["source"] or destination != profile["destination"]:
            return validation_error("Source and destination must match the selected route.")
        if day_name not in DAY_NAMES:
            return validation_error("Please select a valid day of week.")
        parse_time_to_minutes(travel_time)

        prediction = predict_occupancy(route_id, day_name, travel_time)
        save_prediction(prediction)
        alternatives = []
        if prediction["crowd_level"] in {"Medium", "High"}:
            alternatives = route_suggestions(route_id, day_name, travel_time)

        return render_template(
            "prediction.html",
            prediction=prediction,
            suggestions=alternatives,
            day=day_name,
            travel_time=travel_time,
            page_title="Prediction Result",
        )
    except ValueError as exc:
        LOGGER.warning("Validation failed: %s", exc)
        return validation_error(str(exc))
    except Exception as exc:
        LOGGER.exception("Prediction failed: %s", exc)
        flash("The prediction could not be completed. Please check the inputs and try again.", "danger")
        return redirect(url_for("home"))


def predictions_for_all_routes(day_name: str, travel_time: str) -> list:
    return [predict_occupancy(route_id, day_name, travel_time) for route_id in ROUTE_IDS]


def dashboard_payload() -> dict:
    weekday_predictions = predictions_for_all_routes("Monday", "09:00")
    day_predictions = [
        {
            "day": day,
            "occupancy": round(
                sum(predict_occupancy(route_id, day, "09:00")["occupancy"] for route_id in ROUTE_IDS) / len(ROUTE_IDS),
                2,
            ),
        }
        for day in DAY_NAMES
    ]
    peak_values = [
        predict_occupancy(route_id, "Monday", "09:00")["occupancy"]
        for route_id in ROUTE_IDS
    ] + [
        predict_occupancy(route_id, "Monday", "18:00")["occupancy"]
        for route_id in ROUTE_IDS
    ]
    non_peak_values = [
        predict_occupancy(route_id, "Monday", "14:00")["occupancy"]
        for route_id in ROUTE_IDS
    ] + [
        predict_occupancy(route_id, "Monday", "21:00")["occupancy"]
        for route_id in ROUTE_IDS
    ]
    trend_times = ["06:00", "08:00", "10:00", "12:00", "14:00", "16:00", "18:00", "20:00"]
    trend = [
        {
            "time": time_value,
            "occupancy": round(
                sum(predict_occupancy(route_id, "Monday", time_value)["occupancy"] for route_id in ROUTE_IDS) / len(ROUTE_IDS),
                2,
            ),
        }
        for time_value in trend_times
    ]
    sorted_routes = sorted(weekday_predictions, key=lambda item: item["occupancy"], reverse=True)
    metrics = ASSETS["metrics"]

    return {
        "averageOccupancy": round(sum(item["occupancy"] for item in weekday_predictions) / len(weekday_predictions), 2),
        "occupancyByRoute": [{"route": item["route_id"], "occupancy": item["occupancy"]} for item in weekday_predictions],
        "occupancyByDay": day_predictions,
        "peakComparison": {
            "Peak": round(sum(peak_values) / len(peak_values), 2),
            "Non-Peak": round(sum(non_peak_values) / len(non_peak_values), 2),
        },
        "trend": trend,
        "mostCrowded": [{"route": item["route_id"], "occupancy": item["occupancy"]} for item in sorted_routes[:5]],
        "leastCrowded": [{"route": item["route_id"], "occupancy": item["occupancy"]} for item in sorted_routes[-5:]],
        "modelPerformance": metrics,
    }


def admin_statistics() -> dict:
    db = get_db()
    refresh_analytics_summary()
    rows = db.execute("SELECT metric_name, metric_value FROM analytics_summary ORDER BY metric_name").fetchall()
    return {row["metric_name"]: row["metric_value"] for row in rows}


@app.route("/dashboard")
def dashboard():
    payload = dashboard_payload()
    return render_template(
        "dashboard.html",
        dashboard_data=payload,
        admin_stats=admin_statistics(),
        best_info=ASSETS["best_info"],
        page_title="Analytics Dashboard",
    )


@app.route("/history")
def history():
    db = get_db()
    rows = db.execute(
        """
        SELECT id, timestamp, route, source, destination, occupancy, crowd_level
        FROM prediction_history
        ORDER BY timestamp DESC
        """
    ).fetchall()
    return render_template("history.html", history=rows, page_title="Prediction History")


@app.errorhandler(404)
def not_found(_error):
    return render_template("error.html", message="The requested page was not found.", page_title="Page Not Found"), 404


@app.errorhandler(500)
def server_error(error):
    LOGGER.exception("Server error: %s", error)
    return render_template(
        "error.html",
        message="An internal error occurred. Please try again.",
        page_title="Server Error",
    ), 500


if __name__ == "__main__":
    app.run(debug=False, host="127.0.0.1", port=5000)
