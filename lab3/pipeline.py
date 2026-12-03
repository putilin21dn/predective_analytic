"""Core helpers for Lab 3: climate classification + temperature forecasting."""

from __future__ import annotations

import zipfile
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd

CITIES = [
    "Москва",
    "Санкт-Петербург",
    "Сочи",
    "Геленджик",
    "Благовещенск",
    "Находка",
]

# Три климатические зоны, по два города в каждой (требование задания).
CLIMATE_OF_CITY = {
    "Москва": "temperate",
    "Санкт-Петербург": "temperate",
    "Сочи": "black_sea",
    "Геленджик": "black_sea",
    "Благовещенск": "far_east",
    "Находка": "far_east",
}

CLIMATE_LABELS = {
    "temperate": "умеренно-континентальный",
    "black_sea": "субтропический черноморский",
    "far_east": "муссонный дальневосточный",
}

FEATURE_COLS = [
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
    "rain",
    "snowfall",
    "wind_speed_10m",
    "surface_pressure",
]

TS_CHANNELS = [
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
    "surface_pressure",
    "wind_speed_10m",
]


DATA_ARCHIVE = "data.zip"


def extract_data(base: Path | None = None, force: bool = False) -> Path:
    """Unpack data.zip into data/ if the parquet files are not there yet."""
    root = Path(base) if base else Path(__file__).resolve().parent
    target = root / "data"
    parquet_dir = target / "данные"
    if not force and any(parquet_dir.glob("*.parquet")):
        return parquet_dir
    archive = root / DATA_ARCHIVE
    if not archive.exists():
        raise FileNotFoundError(f"No parquet files in {parquet_dir} and no archive {archive}")
    with zipfile.ZipFile(archive) as zf:
        resolved_target = target.resolve()
        for member in zf.namelist():
            # zip slip: архив не должен писать за пределы data/
            if not (resolved_target / member).resolve().is_relative_to(resolved_target):
                raise ValueError(f"Unsafe path in archive: {member}")
        zf.extractall(target)
    if not any(parquet_dir.glob("*.parquet")):
        raise FileNotFoundError(f"Archive {archive} has no parquet files in данные/")
    return parquet_dir


def data_dir(base: Path | None = None) -> Path:
    return extract_data(base)


def load_city_hourly(city: str, base: Path | None = None) -> pd.DataFrame:
    files = sorted(data_dir(base).glob(f"{city}_*.parquet"))
    if not files:
        raise FileNotFoundError(f"No parquet files for {city}")
    frames = [pd.read_parquet(f) for f in files]
    df = pd.concat(frames).sort_index()
    df = df[~df.index.duplicated(keep="first")]
    df["city"] = city
    df["climate"] = CLIMATE_OF_CITY[city]
    return df


def load_all_hourly(base: Path | None = None) -> Dict[str, pd.DataFrame]:
    return {city: load_city_hourly(city, base) for city in CITIES}


def to_daily(hourly: pd.DataFrame) -> pd.DataFrame:
    """Resample hourly telemetry to calendar days."""
    agg = {
        "temperature_2m": "mean",
        "relative_humidity_2m": "mean",
        "precipitation": "sum",
        "rain": "sum",
        "snowfall": "sum",
        "weathercode": "median",
        "wind_speed_10m": "mean",
        "surface_pressure": "mean",
    }
    daily = hourly.drop(columns=["city", "climate"], errors="ignore").resample("D").agg(agg)
    daily["temp_max"] = hourly["temperature_2m"].resample("D").max()
    daily["temp_min"] = hourly["temperature_2m"].resample("D").min()
    daily["wind_max"] = hourly["wind_speed_10m"].resample("D").max()
    daily["precip_hours"] = (hourly["precipitation"] > 0).resample("D").sum()
    daily["city"] = hourly["city"].iloc[0]
    daily["climate"] = hourly["climate"].iloc[0]
    return daily


def fill_gaps(daily: pd.DataFrame) -> pd.DataFrame:
    """Linear interpolation for short weather gaps; climatology for longer holes."""
    out = daily.copy()
    value_cols = [c for c in out.columns if c not in {"city", "climate"}]
    out[value_cols] = out[value_cols].interpolate(method="time", limit=3)
    for col in value_cols:
        doy_mean = out.groupby(out.index.dayofyear)[col].transform("mean")
        out[col] = out[col].fillna(doy_mean).ffill().bfill()
    return out


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    idx = out.index
    out["hour"] = getattr(idx, "hour", 0)
    out["dow"] = idx.dayofweek
    out["day"] = idx.day
    out["month"] = idx.month
    out["year"] = idx.year
    out["doy"] = idx.dayofyear
    out["season"] = ((idx.month % 12 + 3) // 3).astype(int)
    out["hour_sin"] = np.sin(2 * np.pi * out["hour"] / 24)
    out["hour_cos"] = np.cos(2 * np.pi * out["hour"] / 24)
    out["month_sin"] = np.sin(2 * np.pi * out["month"] / 12)
    out["month_cos"] = np.cos(2 * np.pi * out["month"] / 12)
    out["doy_sin"] = np.sin(2 * np.pi * out["doy"] / 365.25)
    out["doy_cos"] = np.cos(2 * np.pi * out["doy"] / 365.25)
    return out


def add_dynamics(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["temp_vel"] = out["temperature_2m"].diff()
    out["temp_acc"] = out["temp_vel"].diff()
    out["pressure_growth"] = out["surface_pressure"].pct_change()
    for w in (3, 7, 14, 30):
        out[f"temp_roll_mean_{w}"] = out["temperature_2m"].rolling(w, min_periods=1).mean()
        out[f"temp_roll_std_{w}"] = out["temperature_2m"].rolling(w, min_periods=1).std()
        out[f"precip_roll_sum_{w}"] = out["precipitation"].rolling(w, min_periods=1).sum()
        out[f"wind_roll_max_{w}"] = out["wind_speed_10m"].rolling(w, min_periods=1).max()
    for lag in (1, 3, 7, 14, 30):
        out[f"temp_lag_{lag}"] = out["temperature_2m"].shift(lag)
        out[f"precip_lag_{lag}"] = out["precipitation"].shift(lag)
        out[f"pressure_lag_{lag}"] = out["surface_pressure"].shift(lag)
    # Climate normal for the day of year from the same city history.
    out["clim_norm_temp"] = out.groupby(out.index.dayofyear)["temperature_2m"].transform("mean")
    out["clim_norm_precip"] = out.groupby(out.index.dayofyear)["precipitation"].transform("mean")
    out["temp_anomaly"] = out["temperature_2m"] - out["clim_norm_temp"]
    return out


def prepare_city_daily(hourly: pd.DataFrame) -> pd.DataFrame:
    daily = fill_gaps(to_daily(hourly))
    daily = add_calendar_features(daily)
    daily = add_dynamics(daily)
    return daily


def window_series(
    daily: pd.DataFrame,
    window: int = 30,
    stride: int = 7,
    channels: Iterable[str] = TS_CHANNELS,
) -> Tuple[np.ndarray, np.ndarray, pd.DatetimeIndex]:
    """Build multivariate windows for TS classification: (n, c, t)."""
    channels = list(channels)
    values = daily[channels].to_numpy(dtype=np.float32)
    climate = daily["climate"].iloc[0]
    starts: List[pd.Timestamp] = []
    X_list: List[np.ndarray] = []
    y_list: List[str] = []
    for start in range(0, len(daily) - window + 1, stride):
        chunk = values[start : start + window].T  # (channels, time)
        if np.isnan(chunk).any():
            continue
        X_list.append(chunk)
        y_list.append(climate)
        starts.append(daily.index[start + window - 1])
    if not X_list:
        return np.empty((0, len(channels), window)), np.array([]), pd.DatetimeIndex([])
    return np.stack(X_list), np.array(y_list), pd.DatetimeIndex(starts)


def aggregate_window_features(daily: pd.DataFrame, window: int = 30, stride: int = 7) -> pd.DataFrame:
    rows = []
    for start in range(0, len(daily) - window + 1, stride):
        w = daily.iloc[start : start + window]
        if w[["temperature_2m", "precipitation", "wind_speed_10m"]].isna().any().any():
            continue
        rows.append(
            {
                "end_date": daily.index[start + window - 1],
                "city": daily["city"].iloc[0],
                "climate": daily["climate"].iloc[0],
                "temp_mean": w["temperature_2m"].mean(),
                "temp_std": w["temperature_2m"].std(),
                "temp_amp": w["temperature_2m"].max() - w["temperature_2m"].min(),
                "temp_min": w["temperature_2m"].min(),
                "temp_max": w["temperature_2m"].max(),
                "precip_sum": w["precipitation"].sum(),
                "precip_days": (w["precipitation"] > 0.1).sum(),
                "snowfall_sum": w["snowfall"].sum(),
                "wind_max": w["wind_speed_10m"].max(),
                "wind_mean": w["wind_speed_10m"].mean(),
                "humidity_mean": w["relative_humidity_2m"].mean(),
                "pressure_mean": w["surface_pressure"].mean(),
                "pressure_std": w["surface_pressure"].std(),
                "month": daily.index[start + window - 1].month,
                "season": int((daily.index[start + window - 1].month % 12 + 3) // 3),
            }
        )
    return pd.DataFrame(rows)


def year_split_mask(dates: pd.DatetimeIndex, split: str) -> np.ndarray:
    years = dates.year
    if split == "train":
        return years <= 2023
    if split == "val":
        return years == 2024
    if split == "test":
        return years == 2025
    raise ValueError(split)


def regression_frame(daily: pd.DataFrame, horizon: int = 30) -> pd.DataFrame:
    out = daily.copy()
    out["y_temp"] = out["temperature_2m"].shift(-horizon)
    out["y_precip"] = out["precipitation"].shift(-horizon)
    return out.dropna(subset=["y_temp"])


def mae(y_true, y_pred) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.mean(np.abs(y_true - y_pred)))


def rmse(y_true, y_pred) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mape(y_true, y_pred) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    denom = np.maximum(np.abs(y_true), 1.0)
    return float(np.mean(np.abs((y_true - y_pred) / denom)) * 100)


def wape(y_true, y_pred) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    denom = np.sum(np.abs(y_true))
    if denom == 0:
        return float("nan")
    return float(np.sum(np.abs(y_true - y_pred)) / denom * 100)


def direction_accuracy(y_true, y_pred, y_base) -> float:
    """Share of correct sign of change vs base (today's temperature)."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    y_base = np.asarray(y_base, dtype=float)
    true_dir = np.sign(y_true - y_base)
    pred_dir = np.sign(y_pred - y_base)
    mask = true_dir != 0
    if mask.sum() == 0:
        return float("nan")
    return float(np.mean(true_dir[mask] == pred_dir[mask]))


def forecast_feature_columns(df: pd.DataFrame) -> List[str]:
    exclude = {
        "city",
        "climate",
        "y_temp",
        "y_precip",
        "weathercode",
        "hour",
        "hour_sin",
        "hour_cos",
    }
    cols = []
    for c in df.columns:
        if c in exclude:
            continue
        if pd.api.types.is_numeric_dtype(df[c]):
            cols.append(c)
    return cols
