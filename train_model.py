import json
import logging
import sqlite3
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, StandardScaler


BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "dataset" / "GTFS_Data.csv"
PROCESSED_DATASET_PATH = BASE_DIR / "dataset" / "Processed_GTFS_Occupancy.csv"
ROOT_DATASET_PATH = BASE_DIR / "GTFS_Data.csv"
MODELS_DIR = BASE_DIR / "models"
DATABASE_PATH = BASE_DIR / "database.db"

ROUTE_DISPLAY = {
    "R01": {"source": "Jammu Bus Stand", "destination": "MIET"},
    "R02": {"source": "Jammu Bus Stand", "destination": "Gandhi Nagar"},
    "R03": {"source": "Jammu Bus Stand", "destination": "Narwal"},
    "R04": {"source": "Jammu Bus Stand", "destination": "Bantalab"},
    "R05": {"source": "Jammu Bus Stand", "destination": "Talab Tillo"},
    "R06": {"source": "Jammu Bus Stand", "destination": "Satwari"},
    "R07": {"source": "Jammu Bus Stand", "destination": "Channi Himmat"},
    "R08": {"source": "Jammu Bus Stand", "destination": "Janipur"},
    "R09": {"source": "Jammu Bus Stand", "destination": "Nagrota"},
    "R10": {"source": "Jammu Bus Stand", "destination": "Sidhra"},
}

DAY_NAMES = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

NUMERIC_FEATURES = [
    "speed",
    "Number_of_trips",
    "SRI",
    "time_hours",
    "arrival_minutes",
    "hour",
    "day_code",
    "is_peak",
    "morning_peak_score",
    "evening_peak_score",
    "office_hour_score",
    "college_release_score",
]

CATEGORICAL_FEATURES = [
    "stop_id_from",
    "stop_id_to",
    "trip_route_code",
    "Degree_of_congestion",
    "travel_period",
]

FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
LOGGER = logging.getLogger("train_model")
warnings.filterwarnings("ignore", category=RuntimeWarning)


def resolve_dataset_path() -> Path:
    if DATASET_PATH.exists():
        return DATASET_PATH
    if ROOT_DATASET_PATH.exists():
        return ROOT_DATASET_PATH
    raise FileNotFoundError("GTFS_Data.csv was not found in dataset/ or project root.")


def normalize_series(series: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce").astype(float)
    min_value = numeric.min()
    max_value = numeric.max()
    if pd.isna(min_value) or pd.isna(max_value) or max_value == min_value:
        return pd.Series(np.zeros(len(numeric)), index=numeric.index)
    return ((numeric - min_value) / (max_value - min_value) * 100).clip(0, 100)


def congestion_to_score(value: str) -> float:
    mapping = {
        "very smooth": 12.0,
        "smooth": 28.0,
        "mild congestion": 56.0,
        "heavy congestion": 86.0,
    }
    return mapping.get(str(value).strip().lower(), 45.0)


def parse_arrival_minutes(series: pd.Series) -> pd.Series:
    parts = series.fillna("00:00:00").astype(str).str.extract(r"(?P<h>\d{1,2}):(?P<m>\d{1,2})(?::(?P<s>\d{1,2}))?")
    hours = pd.to_numeric(parts["h"], errors="coerce").fillna(0) % 24
    minutes = pd.to_numeric(parts["m"], errors="coerce").fillna(0)
    seconds = pd.to_numeric(parts["s"], errors="coerce").fillna(0)
    return (hours * 60 + minutes + seconds / 60).astype(float)


def extract_trip_route_code(series: pd.Series) -> pd.Series:
    codes = series.fillna("UNKNOWN").astype(str).str.extract(r"NORMAL_([^_]+)", expand=False)
    return codes.fillna("UNKNOWN").str.strip().replace("", "UNKNOWN")


def travel_period_from_hour(hour: pd.Series) -> pd.Series:
    bins = []
    for value in hour.fillna(0).astype(int):
        if 6 <= value < 11:
            bins.append("Morning Peak")
        elif 11 <= value < 16:
            bins.append("Midday")
        elif 16 <= value < 21:
            bins.append("Evening Peak")
        else:
            bins.append("Off Peak")
    return pd.Series(bins, index=hour.index)


def peak_score(hour_value: pd.Series, center: float, spread: float) -> pd.Series:
    numeric = pd.to_numeric(hour_value, errors="coerce").fillna(0).astype(float)
    return np.exp(-((numeric - center) ** 2) / (2 * spread**2)) * 100


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    required_columns = {
        "stop_id_from",
        "stop_id_to",
        "trip_id",
        "arrival_time",
        "time",
        "speed",
        "Number_of_trips",
        "SRI",
        "Degree_of_congestion",
    }
    missing = required_columns.difference(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {', '.join(sorted(missing))}")

    cleaned = df.copy()
    cleaned["speed"] = pd.to_numeric(cleaned["speed"], errors="coerce")
    cleaned["Number_of_trips"] = pd.to_numeric(cleaned["Number_of_trips"], errors="coerce")
    cleaned["SRI"] = pd.to_numeric(cleaned["SRI"], errors="coerce")
    cleaned["time_hours"] = pd.to_numeric(cleaned["time"], errors="coerce")
    cleaned["arrival_minutes"] = parse_arrival_minutes(cleaned["arrival_time"])
    cleaned["hour"] = (cleaned["arrival_minutes"] // 60).astype(int)
    hour_float = cleaned["arrival_minutes"] / 60
    cleaned["morning_peak_score"] = peak_score(hour_float, 8.5, 1.15)
    cleaned["evening_peak_score"] = peak_score(hour_float, 17.5, 1.20)
    cleaned["college_release_score"] = peak_score(hour_float, 15.25, 1.45)
    cleaned["office_hour_score"] = cleaned[["morning_peak_score", "evening_peak_score"]].max(axis=1)
    cleaned["trip_route_code"] = extract_trip_route_code(cleaned["trip_id"])
    cleaned["Degree_of_congestion"] = cleaned["Degree_of_congestion"].fillna("Smooth").astype(str)
    cleaned["congestion_score"] = cleaned["Degree_of_congestion"].map(congestion_to_score)
    cleaned["is_peak"] = cleaned["hour"].between(7, 10).astype(int) | cleaned["hour"].between(17, 20).astype(int)
    cleaned["is_peak"] = cleaned["is_peak"].astype(int)
    cleaned["travel_period"] = travel_period_from_hour(cleaned["hour"])
    hashed_days = pd.util.hash_pandas_object(cleaned["trip_id"].fillna("UNKNOWN"), index=False)
    cleaned["day_code"] = (hashed_days % 7).astype(int)

    for column in [
        "speed",
        "Number_of_trips",
        "SRI",
        "time_hours",
        "arrival_minutes",
        "hour",
        "morning_peak_score",
        "evening_peak_score",
        "office_hour_score",
        "college_release_score",
    ]:
        cleaned[column] = cleaned[column].replace([np.inf, -np.inf], np.nan)
        median = cleaned[column].median()
        cleaned[column] = cleaned[column].fillna(median)
        if column in {"speed", "Number_of_trips", "SRI", "time_hours"}:
            lower = cleaned[column].quantile(0.01)
            upper = cleaned[column].quantile(0.99)
            if pd.notna(lower) and pd.notna(upper) and lower < upper:
                cleaned[column] = cleaned[column].clip(lower, upper)

    cleaned["stop_id_from"] = cleaned["stop_id_from"].astype(str)
    cleaned["stop_id_to"] = cleaned["stop_id_to"].astype(str)
    return cleaned


def derive_occupancy_percentage(df: pd.DataFrame) -> pd.Series:
    congestion_component = df["congestion_score"]
    service_demand_component = normalize_series(df["Number_of_trips"])
    speed_pressure_component = 100 - normalize_series(df["speed"])
    sri_component = normalize_series(df["SRI"])
    travel_time_component = normalize_series(df["time_hours"])
    office_hour_component = df["office_hour_score"]
    college_release_component = df["college_release_score"]
    night_relief = np.where((df["hour"] < 6) | (df["hour"] >= 21), 7.0, 0.0)
    weekend_relief = np.where(df["day_code"].isin([5, 6]), 3.0, 0.0)

    occupancy = (
        0.34 * congestion_component
        + 0.16 * speed_pressure_component
        + 0.13 * service_demand_component
        + 0.11 * sri_component
        + 0.06 * travel_time_component
        + 0.20 * office_hour_component
        + 0.06 * college_release_component
        - night_relief
        - weekend_relief
    )
    office_floor = (
        58
        + 14 * (office_hour_component / 100)
        + 8 * (service_demand_component / 100)
        + 6 * (congestion_component / 100)
    )
    occupancy = np.where(office_hour_component >= 50, np.maximum(occupancy, office_floor), occupancy)
    return pd.Series(np.clip(occupancy, 3, 100), index=df.index).round(2)


def build_preprocessor() -> ColumnTransformer:
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
            ("scaler", StandardScaler()),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, NUMERIC_FEATURES),
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
        ]
    )


def evaluate_model(name: str, model, x_test, y_test) -> dict:
    predictions = model.predict(x_test)
    return {
        "model": name,
        "mae": round(float(mean_absolute_error(y_test, predictions)), 4),
        "rmse": round(float(np.sqrt(mean_squared_error(y_test, predictions))), 4),
        "r2": round(float(r2_score(y_test, predictions)), 4),
    }


def crowd_level(occupancy: float) -> str:
    if occupancy <= 40:
        return "Low"
    if occupancy <= 70:
        return "Medium"
    return "High"


def create_route_profiles(df: pd.DataFrame) -> dict:
    route_pairs = (
        df.groupby(["stop_id_from", "stop_id_to"])
        .agg(
            record_count=("trip_id", "count"),
            speed=("speed", "median"),
            Number_of_trips=("Number_of_trips", "median"),
            SRI=("SRI", "median"),
            time_hours=("time_hours", "median"),
            Degree_of_congestion=("Degree_of_congestion", lambda s: s.mode().iloc[0] if not s.mode().empty else "Smooth"),
            trip_route_code=("trip_route_code", lambda s: s.mode().iloc[0] if not s.mode().empty else "UNKNOWN"),
        )
        .sort_values("record_count", ascending=False)
        .head(10)
        .reset_index()
    )

    profiles = {}
    for index, route_id in enumerate(ROUTE_DISPLAY.keys()):
        row = route_pairs.iloc[index % len(route_pairs)]
        display = ROUTE_DISPLAY[route_id]
        profiles[route_id] = {
            "route_id": route_id,
            "source": display["source"],
            "destination": display["destination"],
            "route_name": f"{route_id} - {display['source']} to {display['destination']}",
            "representative_stop_id_from": str(row["stop_id_from"]),
            "representative_stop_id_to": str(row["stop_id_to"]),
            "speed": round(float(row["speed"]), 4),
            "Number_of_trips": round(float(row["Number_of_trips"]), 4),
            "SRI": round(float(row["SRI"]), 4),
            "time_hours": round(float(row["time_hours"]), 6),
            "Degree_of_congestion": str(row["Degree_of_congestion"]),
            "trip_route_code": str(row["trip_route_code"]),
            "record_count": int(row["record_count"]),
        }
    return profiles


def init_database() -> None:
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


def train_all() -> dict:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    dataset_path = resolve_dataset_path()
    LOGGER.info("Loading dataset from %s", dataset_path)
    raw_df = pd.read_csv(dataset_path)
    df = clean_dataset(raw_df)
    df["Occupancy_Percentage"] = derive_occupancy_percentage(df)
    df["Crowd_Level"] = df["Occupancy_Percentage"].map(crowd_level)
    df.to_csv(PROCESSED_DATASET_PATH, index=False)

    x = df[FEATURE_COLUMNS]
    y = df["Occupancy_Percentage"]
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=42
    )

    preprocessor = build_preprocessor()
    x_train_processed = preprocessor.fit_transform(x_train)
    x_test_processed = preprocessor.transform(x_test)

    linear_regression = LinearRegression()
    random_forest = RandomForestRegressor(
        n_estimators=160,
        random_state=42,
        min_samples_leaf=3,
        n_jobs=-1,
    )

    LOGGER.info("Training Linear Regression")
    linear_regression.fit(x_train_processed, y_train)
    LOGGER.info("Training Random Forest Regressor")
    random_forest.fit(x_train_processed, y_train)

    metrics = [
        evaluate_model("Linear Regression", linear_regression, x_test_processed, y_test),
        evaluate_model("Random Forest Regressor", random_forest, x_test_processed, y_test),
    ]
    best_metric = sorted(metrics, key=lambda item: (item["rmse"], -item["r2"]))[0]

    route_profiles = create_route_profiles(df)
    summary = {
        "dataset_rows": int(len(df)),
        "target_mean": round(float(df["Occupancy_Percentage"].mean()), 4),
        "target_min": round(float(df["Occupancy_Percentage"].min()), 4),
        "target_max": round(float(df["Occupancy_Percentage"].max()), 4),
        "best_model": best_metric["model"],
        "feature_columns": FEATURE_COLUMNS,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "occupancy_formula": (
            "0.34*congestion + 0.16*inverse_speed + 0.13*number_of_trips "
            "+ 0.11*SRI + 0.06*travel_time + 0.20*office_hour_score "
            "+ 0.06*college_release_score - night/weekend relief, with an office-hour occupancy floor"
        ),
    }

    joblib.dump(random_forest, MODELS_DIR / "random_forest.pkl")
    joblib.dump(linear_regression, MODELS_DIR / "linear_regression.pkl")
    joblib.dump(preprocessor, MODELS_DIR / "preprocessor.pkl")
    (MODELS_DIR / "model_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (MODELS_DIR / "best_model.json").write_text(json.dumps({**best_metric, **summary}, indent=2), encoding="utf-8")
    (MODELS_DIR / "route_profiles.json").write_text(json.dumps(route_profiles, indent=2), encoding="utf-8")
    init_database()

    LOGGER.info("Training complete. Best model: %s", best_metric["model"])
    return {"metrics": metrics, "best": best_metric, "summary": summary}


if __name__ == "__main__":
    result = train_all()
    print(json.dumps(result, indent=2))
