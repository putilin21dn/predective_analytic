"""Store sales: metrics, clustering, 16-day forecast.

The notebook `analysis.ipynb` is the write-up. This file is the calculation.

Decisions that must not move after the validation scores are printed:
- features and the holiday ratio use only dates before 2017-07-31
- k is the maximum silhouette on k=2..8, smaller k wins a tie
- the model inside a cluster is chosen by RMSLE on the validation days
  that are not an observed national holiday
- 2017-08-16..31 has no sales in this folder, so it is not scored
"""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
FIG = ROOT / "figures"
OUT = ROOT / "outputs"
VAL_START = pd.Timestamp("2017-07-31")
VAL_END = pd.Timestamp("2017-08-15")
FORECAST_START = pd.Timestamp("2017-08-16")
FORECAST_END = pd.Timestamp("2017-08-31")
FEATURE_COLS = [
    "zero_share",
    "cv",
    "acf7",
    "weekly_amp",
    "acf364",
    "aug_lift",
    "trend_90",
    "promo_corr",
]
# Simpler models win an exact tie. Mean and weekly naive are baselines,
# but they may be selected if nothing beats them.
MODEL_ORDER = [
    "mean_28",
    "seasonal_naive_7",
    "dow_mean_12",
    "seasonal_naive_364",
    "cluster_promo",
    "dow_promo",
]
HOLIDAY_TYPES = ["Holiday", "Transfer", "Additional", "Bridge"]
TRAIN_ARCHIVE = "train.csv.zip"


def extract_train(base: Path | None = None) -> Path:
    """Unpack data/train.csv.zip into data/ if train.csv is not there yet."""
    root = Path(base) if base else Path(__file__).resolve().parent
    data = root / "data"
    target = data / "train.csv"
    if target.exists():
        return target
    archive = data / TRAIN_ARCHIVE
    if not archive.exists():
        raise FileNotFoundError(f"No {target.name} and no archive {archive}")
    with zipfile.ZipFile(archive) as zf:
        if zf.namelist() != ["train.csv"]:
            raise ValueError(f"Archive {archive} must contain only train.csv")
        resolved = target.resolve()
        if not resolved.is_relative_to(data.resolve()):
            raise ValueError("Unsafe path in archive")
        zf.extract("train.csv", data)
    if not target.exists():
        raise FileNotFoundError(f"Archive {archive} did not produce train.csv")
    return target


def load_frames() -> dict[str, pd.DataFrame]:
    train = pd.read_csv(extract_train(), parse_dates=["date"])
    test = pd.read_csv(DATA / "test.csv", parse_dates=["date"])
    stores = pd.read_csv(DATA / "stores.csv")
    stores = stores.rename(columns={"cluster": "store_cluster"})
    holidays = pd.read_csv(DATA / "holidays_events.csv", parse_dates=["date"])
    oil = pd.read_csv(DATA / "oil.csv", parse_dates=["date"])
    transactions = pd.read_csv(DATA / "transactions.csv", parse_dates=["date"])
    return {
        "train": train,
        "test": test,
        "stores": stores,
        "holidays": holidays,
        "oil": oil,
        "transactions": transactions,
    }


def to_panel(frame: pd.DataFrame, value: str) -> pd.DataFrame:
    panel = frame.pivot(index="date", columns=["store_nbr", "family"], values=value)
    return panel.sort_index().sort_index(axis=1)


def column_corr(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Pearson correlation of matching columns. Constant columns return 0."""
    a = left - left.mean(axis=0)
    b = right - right.mean(axis=0)
    num = (a * b).sum(axis=0)
    den = np.sqrt((a * a).sum(axis=0) * (b * b).sum(axis=0))
    out = np.zeros(left.shape[1], dtype=float)
    np.divide(num, den, out=out, where=den > 1e-8)
    return out


def lagged_corr(panel: pd.DataFrame, lag_days: int, before: pd.Timestamp) -> np.ndarray:
    dates = panel.index
    partner = dates - pd.Timedelta(days=lag_days)
    keep = (dates < before) & (partner < before) & partner.isin(dates)
    current = panel.loc[dates[keep]].to_numpy(dtype=float)
    previous = panel.loc[partner[keep]].to_numpy(dtype=float)
    return column_corr(current, previous)


def rmsle(y: np.ndarray, yhat: np.ndarray) -> float:
    pred = np.clip(yhat, 0, None)
    return float(np.sqrt(np.mean((np.log1p(y) - np.log1p(pred)) ** 2)))


def wape(y: np.ndarray, yhat: np.ndarray) -> float:
    denom = float(np.sum(np.abs(y)))
    if denom == 0:
        return float("nan")
    return float(np.sum(np.abs(y - np.clip(yhat, 0, None))) / denom)


def mae(y: np.ndarray, yhat: np.ndarray) -> float:
    return float(np.mean(np.abs(y - np.clip(yhat, 0, None))))


def future_dates(start: pd.Timestamp, end: pd.Timestamp) -> pd.DatetimeIndex:
    return pd.date_range(start, end, freq="D")


def repeat_last_week(sales: pd.DataFrame, origin: pd.Timestamp, horizon: pd.DatetimeIndex) -> np.ndarray:
    """Seasonal naive, period 7.

    Horizon is 16 days, so lag 7 of the later dates falls inside the horizon.
    Those dates are not known at the origin. Each forecast day gets the last
    observed same weekday.
    """
    hist = sales.loc[sales.index < origin]
    last = {}
    for dow in range(7):
        same = hist.loc[hist.index.dayofweek == dow]
        if same.empty:
            raise RuntimeError(f"no history for weekday {dow}")
        last[dow] = same.iloc[-1].to_numpy(dtype=float)
    return np.vstack([last[int(day.dayofweek)] for day in horizon])


def same_weekday_last_year(sales: pd.DataFrame, horizon: pd.DatetimeIndex) -> np.ndarray:
    lagged = horizon - pd.Timedelta(days=364)
    missing = [day for day in lagged if day not in sales.index]
    if missing:
        raise RuntimeError(f"lag 364 missing from the panel: {missing[:3]}")
    if list(lagged.dayofweek) != list(horizon.dayofweek):
        raise RuntimeError("lag 364 did not keep the weekday")
    return sales.loc[lagged].to_numpy(dtype=float)


def dow_mean(sales: pd.DataFrame, origin: pd.Timestamp, horizon: pd.DatetimeIndex, weeks: int) -> np.ndarray:
    hist = sales.loc[sales.index < origin]
    level = {}
    for dow in range(7):
        same = hist.loc[hist.index.dayofweek == dow].iloc[-weeks:]
        if len(same) < weeks:
            raise RuntimeError(f"need {weeks} weeks, have {len(same)} for weekday {dow}")
        level[dow] = same.mean().to_numpy(dtype=float)
    return np.vstack([level[int(day.dayofweek)] for day in horizon])


def mean_28(sales: pd.DataFrame, origin: pd.Timestamp, horizon: pd.DatetimeIndex) -> np.ndarray:
    hist = sales.loc[sales.index < origin].iloc[-28:]
    mu = hist.mean().to_numpy(dtype=float)
    return np.repeat(mu[None, :], len(horizon), axis=0)


def fit_dow_window(sales: pd.DataFrame, promo: pd.DataFrame, origin: pd.Timestamp) -> dict[str, np.ndarray]:
    """Last 112 days before origin: weekday level plus a promotion slope.

    onpromotion is a count of promoted items, not a 0/1 flag.
    """
    start = origin - pd.Timedelta(days=112)
    window = sales.index[(sales.index >= start) & (sales.index < origin)]
    counts = pd.Series(window.dayofweek).value_counts()
    if counts.min() < 8:
        raise RuntimeError(f"weekday coverage in the 112-day window is too thin: {counts.to_dict()}")
    y = sales.loc[window].to_numpy(dtype=float)
    p = promo.loc[window].to_numpy(dtype=float)
    dow = window.dayofweek.to_numpy()
    dow_level = np.zeros((7, y.shape[1]), dtype=float)
    dow_pmean = np.zeros((7, y.shape[1]), dtype=float)
    level = np.zeros_like(y)
    p_mean = np.zeros_like(y)
    for day in range(7):
        mask = dow == day
        dow_level[day] = y[mask].mean(axis=0)
        dow_pmean[day] = p[mask].mean(axis=0)
        level[mask] = dow_level[day]
        p_mean[mask] = dow_pmean[day]
    p_dm = p - p_mean
    resid = y - level
    den = (p_dm ** 2).sum(axis=0)
    num = (resid * p_dm).sum(axis=0)
    b_add = np.divide(num, den, out=np.zeros(y.shape[1]), where=den > 1e-8)
    return {
        "dow_level": dow_level,
        "dow_pmean": dow_pmean,
        "b_add": b_add,
        "level": level,
        "p_dm": p_dm,
        "resid": resid,
    }


def predict_additive(pack: dict[str, np.ndarray], horizon: pd.DatetimeIndex, future_promo: np.ndarray) -> np.ndarray:
    dow = horizon.dayofweek.to_numpy()
    level = pack["dow_level"][dow]
    p_mean = pack["dow_pmean"][dow]
    yhat = level + pack["b_add"] * (future_promo - p_mean)
    return np.clip(yhat, 0, None)


def relative_promo_slopes(pack: dict[str, np.ndarray], labels: np.ndarray) -> np.ndarray:
    """One elasticity per cluster: residual / level = b * centered promotion.

    An additive slope cannot be shared: grocery and books are not on the same scale.
    """
    level = pack["level"]
    usable = level > 1.0
    relative = np.zeros_like(level)
    relative[usable] = pack["resid"][usable] / level[usable]
    slopes = np.zeros(labels.shape[0], dtype=float)
    for cluster in np.unique(labels):
        cols = np.where(labels == cluster)[0]
        rr = relative[:, cols]
        pp = pack["p_dm"][:, cols]
        ok = usable[:, cols]
        den = float((pp[ok] ** 2).sum())
        num = float((rr[ok] * pp[ok]).sum()) if den > 1e-8 else 0.0
        slopes[cols] = num / den if den > 1e-8 else 0.0
    return slopes


def predict_relative(
    pack: dict[str, np.ndarray],
    slopes: np.ndarray,
    horizon: pd.DatetimeIndex,
    future_promo: np.ndarray,
) -> np.ndarray:
    dow = horizon.dayofweek.to_numpy()
    level = pack["dow_level"][dow]
    p_mean = pack["dow_pmean"][dow]
    yhat = level * (1.0 + slopes * (future_promo - p_mean))
    return np.clip(yhat, 0, None)


def promo_on(promo: pd.DataFrame, horizon: pd.DatetimeIndex) -> np.ndarray:
    missing = [day for day in horizon if day not in promo.index]
    if missing:
        raise RuntimeError(f"promotion is unknown on {missing[:3]}")
    return promo.loc[horizon].to_numpy(dtype=float)


def all_forecasts(
    sales: pd.DataFrame,
    promo: pd.DataFrame,
    origin: pd.Timestamp,
    horizon: pd.DatetimeIndex,
    labels: np.ndarray,
) -> dict[str, np.ndarray]:
    future_promo = promo_on(promo, horizon)
    pack = fit_dow_window(sales, promo, origin)
    slopes = relative_promo_slopes(pack, labels)
    return {
        "mean_28": mean_28(sales, origin, horizon),
        "seasonal_naive_7": repeat_last_week(sales, origin, horizon),
        "dow_mean_12": dow_mean(sales, origin, horizon, weeks=12),
        "seasonal_naive_364": same_weekday_last_year(sales, horizon),
        "dow_promo": predict_additive(pack, horizon, future_promo),
        "cluster_promo": predict_relative(pack, slopes, horizon, future_promo),
    }


def observed_national_holidays(holidays: pd.DataFrame) -> pd.DatetimeIndex:
    mask = (
        (holidays["locale"] == "National")
        & (~holidays["transferred"])
        & (holidays["type"].isin(HOLIDAY_TYPES))
    )
    return pd.DatetimeIndex(holidays.loc[mask, "date"].drop_duplicates()).sort_values()


def build_features(sales: pd.DataFrame, promo: pd.DataFrame, before: pd.Timestamp) -> pd.DataFrame:
    hist = sales.loc[sales.index < before]
    values = hist.to_numpy(dtype=float)
    mean = values.mean(axis=0)
    std = values.std(axis=0)
    cv = np.divide(std, mean, out=np.zeros_like(mean), where=mean >= 1.0)
    dow = hist.index.dayofweek.to_numpy()
    dow_means = np.vstack([values[dow == day].mean(axis=0) for day in range(7)])
    weekly_amp = (dow_means.max(axis=0) - dow_means.min(axis=0)) / (mean + 1.0)
    august = values[hist.index.month == 8]
    aug_lift = np.log1p(august.mean(axis=0)) - np.log1p(mean)
    end = before - pd.Timedelta(days=1)
    last_start = end - pd.Timedelta(days=89)
    prev_end = last_start - pd.Timedelta(days=1)
    prev_start = prev_end - pd.Timedelta(days=89)
    last = sales.loc[(sales.index >= last_start) & (sales.index <= end)].to_numpy(dtype=float)
    prev = sales.loc[(sales.index >= prev_start) & (sales.index <= prev_end)].to_numpy(dtype=float)
    trend_90 = np.log1p(last.mean(axis=0)) - np.log1p(prev.mean(axis=0))
    promo_hist = promo.loc[hist.index].to_numpy(dtype=float)
    frame = pd.DataFrame(
        {
            "zero_share": (values == 0).mean(axis=0),
            "cv": cv,
            "acf7": lagged_corr(sales, 7, before),
            "weekly_amp": weekly_amp,
            "acf364": lagged_corr(sales, 364, before),
            "aug_lift": aug_lift,
            "trend_90": trend_90,
            "promo_corr": column_corr(values, promo_hist),
            "mean_sales": mean,
        },
        index=sales.columns,
    )
    return frame


def choose_k(scaled: np.ndarray) -> tuple[int, pd.DataFrame]:
    rows = []
    for k in range(2, 9):
        model = KMeans(n_clusters=k, n_init=10, random_state=42)
        labels = model.fit_predict(scaled)
        score = float(silhouette_score(scaled, labels, metric="euclidean"))
        rows.append({"k": k, "silhouette": score, "inertia": float(model.inertia_)})
    table = pd.DataFrame(rows)
    # Smaller k wins a tie so a flat curve does not invent extra clusters.
    best = table.sort_values(["silhouette", "k"], ascending=[False, True]).iloc[0]
    return int(best["k"]), table


def relabel_by_zero_share(labels: np.ndarray, zero_share: np.ndarray, mean_sales: np.ndarray) -> np.ndarray:
    """KMeans ids are arbitrary. Cluster 0 is the lowest zero share."""
    scores = []
    for cluster in np.unique(labels):
        mask = labels == cluster
        scores.append((float(zero_share[mask].mean()), -float(mean_sales[mask].mean()), int(cluster)))
    scores.sort()
    mapping = {old: new for new, (_, _, old) in enumerate(scores)}
    return np.array([mapping[int(label)] for label in labels], dtype=int)


def local_holiday_ratio(
    sales: pd.DataFrame,
    stores: pd.DataFrame,
    holidays: pd.DataFrame,
    before: pd.Timestamp,
) -> tuple[float, int]:
    hol = holidays[
        (holidays["locale"] == "Local")
        & (~holidays["transferred"])
        & (holidays["type"].isin(["Holiday", "Transfer"]))
        & (holidays["date"] < before)
    ]
    by_city = stores.groupby("city")["store_nbr"].apply(list).to_dict()
    ratios: list[np.ndarray] = []
    for row in hol.itertuples(index=False):
        if row.date not in sales.index:
            continue
        store_ids = by_city.get(row.locale_name, [])
        if not store_ids:
            continue
        cols = sales.columns.get_level_values(0).isin(store_ids)
        previous = sales.index[(sales.index < row.date) & (sales.index.dayofweek == row.date.dayofweek)][-12:]
        if len(previous) < 8:
            continue
        base = sales.loc[previous].to_numpy(dtype=float)[:, cols].mean(axis=0)
        actual = sales.loc[row.date].to_numpy(dtype=float)[cols]
        ok = base > 1.0
        if ok.any():
            ratios.append(actual[ok] / base[ok])
    if not ratios:
        return float("nan"), 0
    pooled = np.concatenate(ratios)
    return float(np.median(pooled)), int(pooled.size)


def slice_metrics(y: np.ndarray, yhat: np.ndarray, rows: np.ndarray, cols: np.ndarray) -> dict[str, float]:
    actual = y[rows][:, cols]
    pred = yhat[rows][:, cols]
    return {"rmsle": rmsle(actual, pred), "wape": wape(actual, pred), "mae": mae(actual, pred)}


def score_models(
    forecasts: dict[str, np.ndarray],
    actual: np.ndarray,
    labels: np.ndarray,
    select_rows: np.ndarray,
) -> pd.DataFrame:
    rows = []
    for name in MODEL_ORDER:
        pred = forecasts[name]
        for cluster in range(labels.max() + 1):
            cols = np.where(labels == cluster)[0]
            metrics = slice_metrics(actual, pred, select_rows, cols)
            rows.append({"model": name, "cluster": int(cluster), "n_series": int(cols.size), **metrics})
        overall = slice_metrics(actual, pred, select_rows, np.arange(labels.size))
        rows.append({"model": name, "cluster": -1, "n_series": int(labels.size), **overall})
    return pd.DataFrame(rows)


def choose_models(scores: pd.DataFrame) -> dict[int, str]:
    chosen = {}
    part = scores[scores["cluster"] >= 0]
    rank = {name: i for i, name in enumerate(MODEL_ORDER)}
    for cluster, group in part.groupby("cluster"):
        group = group.copy()
        group["tie"] = group["model"].map(rank)
        group = group.sort_values(["rmsle", "tie"])
        chosen[int(cluster)] = str(group.iloc[0]["model"])
    return chosen


def stitch(forecasts: dict[str, np.ndarray], labels: np.ndarray, chosen: dict[int, str]) -> np.ndarray:
    out = np.zeros_like(next(iter(forecasts.values())))
    for cluster, name in chosen.items():
        cols = labels == cluster
        out[:, cols] = forecasts[name][:, cols]
    return out


def apply_local_holiday(
    yhat: np.ndarray,
    horizon: pd.DatetimeIndex,
    sales_columns: pd.MultiIndex,
    stores: pd.DataFrame,
    ratio: float,
) -> np.ndarray:
    """Scale Ambato on 2017-08-24 if the historical local-holiday ratio is material.

    The ratio is estimated before the validation window and is not chosen by RMSLE.
    """
    if not np.isfinite(ratio) or 0.9 <= ratio <= 1.1:
        return yhat
    if pd.Timestamp("2017-08-24") not in horizon:
        return yhat
    row = int(np.where(horizon == pd.Timestamp("2017-08-24"))[0][0])
    ambato = set(stores.loc[stores["city"] == "Ambato", "store_nbr"])
    cols = sales_columns.get_level_values(0).isin(ambato)
    adjusted = yhat.copy()
    adjusted[row, cols] *= ratio
    return np.clip(adjusted, 0, None)


def save_fig(fig: plt.Figure, name: str) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / name, dpi=120, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    data = load_frames()
    train = data["train"]
    test = data["test"]
    sales = to_panel(train, "sales")
    promo_train = to_panel(train, "onpromotion")
    promo_test = to_panel(test, "onpromotion").reindex(columns=sales.columns)
    promo = pd.concat([promo_train, promo_test]).sort_index()
    if not sales.columns.equals(promo_train.columns):
        raise RuntimeError("sales and promotion panels are not aligned")

    features = build_features(sales, promo, VAL_START)
    scaled = StandardScaler().fit_transform(features[FEATURE_COLS].to_numpy(dtype=float))
    k, silhouette_table = choose_k(scaled)
    raw_labels = KMeans(n_clusters=k, n_init=10, random_state=42).fit_predict(scaled)
    labels = relabel_by_zero_share(raw_labels, features["zero_share"].to_numpy(), features["mean_sales"].to_numpy())

    val_horizon = future_dates(VAL_START, VAL_END)
    actual = sales.loc[val_horizon].to_numpy(dtype=float)
    national = observed_national_holidays(data["holidays"])
    dropped = val_horizon.isin(national)
    select_rows = ~dropped
    forecasts = all_forecasts(sales, promo, VAL_START, val_horizon, labels)
    scores = score_models(forecasts, actual, labels, select_rows)
    chosen = choose_models(scores)
    stitched = stitch(forecasts, labels, chosen)

    full_rows = np.ones(len(val_horizon), dtype=bool)
    full_scores = []
    for cluster in range(k):
        cols = np.where(labels == cluster)[0]
        naive = slice_metrics(actual, forecasts["seasonal_naive_7"], full_rows, cols)
        model = slice_metrics(actual, stitched, full_rows, cols)
        full_scores.append(
            {
                "cluster": cluster,
                "model": chosen[cluster],
                "n_series": int(cols.size),
                "naive7_rmsle": naive["rmsle"],
                "model_rmsle": model["rmsle"],
                "naive7_wape": naive["wape"],
                "model_wape": model["wape"],
                "model_mae": model["mae"],
            }
        )
    overall_naive = slice_metrics(actual, forecasts["seasonal_naive_7"], full_rows, np.arange(labels.size))
    overall_model = slice_metrics(actual, stitched, full_rows, np.arange(labels.size))

    # One model for every series, chosen on the same selection rows, for comparison.
    overall_select = scores[scores["cluster"] == -1].sort_values("rmsle")
    global_name = str(overall_select.iloc[0]["model"])
    global_pred = forecasts[global_name]
    global_full = slice_metrics(actual, global_pred, full_rows, np.arange(labels.size))

    ratio, ratio_n = local_holiday_ratio(sales, data["stores"], data["holidays"], VAL_START)
    forecast_horizon = future_dates(FORECAST_START, FORECAST_END)
    final_forecasts = all_forecasts(sales, promo, FORECAST_START, forecast_horizon, labels)
    final = stitch(final_forecasts, labels, chosen)
    final = apply_local_holiday(final, forecast_horizon, sales.columns, data["stores"], ratio)

    assignment = features.copy()
    assignment["cluster"] = labels
    assignment = assignment.reset_index()
    long = (
        pd.DataFrame(final, index=forecast_horizon, columns=sales.columns)
        .stack(["store_nbr", "family"], future_stack=True)
        .rename("sales")
        .reset_index()
    )
    # pandas stack names depend on version; normalize
    if "level_0" in long.columns:
        long = long.rename(columns={"level_0": "date"})
    long = long.merge(assignment[["store_nbr", "family", "cluster"]], on=["store_nbr", "family"], how="left")
    submission = test[["id", "date", "store_nbr", "family"]].merge(
        long[["date", "store_nbr", "family", "sales", "cluster"]],
        on=["date", "store_nbr", "family"],
        how="left",
    )
    if submission["sales"].isna().any():
        raise RuntimeError("forecast did not cover every test row")

    assignment.to_csv(OUT / "clusters.csv", index=False)
    submission[["id", "date", "store_nbr", "family", "cluster", "sales"]].to_csv(
        OUT / "forecast.csv", index=False
    )
    submission[["id", "sales"]].to_csv(OUT / "submission.csv", index=False)
    silhouette_table.to_csv(OUT / "silhouette.csv", index=False)
    scores.to_csv(OUT / "validation_scores.csv", index=False)
    pd.DataFrame(full_scores).to_csv(OUT / "chosen_by_cluster.csv", index=False)

    summary = {
        "k": k,
        "silhouette": silhouette_table.to_dict(orient="records"),
        "chosen": {str(c): name for c, name in chosen.items()},
        "selection_dropped_dates": [str(day.date()) for day in val_horizon[dropped]],
        "local_holiday_ratio": ratio,
        "local_holiday_n": ratio_n,
        "holiday_adjustment_applied": bool(np.isfinite(ratio) and not (0.9 <= ratio <= 1.1)),
        "overall_naive_16d": overall_naive,
        "overall_cluster_models_16d": overall_model,
        "global_model": global_name,
        "global_model_16d": global_full,
        "by_cluster_16d": full_scores,
        "cluster_sizes": {str(c): int((labels == c).sum()) for c in range(k)},
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
