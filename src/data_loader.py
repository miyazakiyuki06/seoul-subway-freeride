"""Relative-path cached data loader, single-view filters, IQR & KPI calculations."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

# Project root (where app.py lives) — strictly relative, zero hardcoded user paths
HERE = Path(__file__).resolve().parent.parent
DATA_DIR = HERE / "data"

REQUIRED_FILES: tuple[str, ...] = (
    "monthly_trend.csv",
    "station_yearly.csv",
    "hourly_profile.csv",
    "district_yearly.csv",
    "seoul_districts_geojson.json",
    "metadata.json",
)
OPTIONAL_FILES: tuple[str, ...] = ("hourly_station_profile.csv",)

SEOUL_CORE_LINES: list[str] = [f"{i}호선" for i in range(1, 9)]
SEOUL_ZONES: list[str] = ["도심권", "동북권", "서북권", "서남권", "동남권"]


def _to_bool_series(series: pd.Series) -> pd.Series:
    """Safely convert mixed boolean/string/int columns to strict bool."""
    if series.dtype == bool:
        return series
    return (
        series.astype(str)
        .str.strip()
        .str.lower()
        .isin({"true", "1", "1.0", "yes", "y", "t"})
    )


def check_data_ready(data_dir: Path | None = None) -> tuple[bool, list[str]]:
    """Return (ready, missing_filenames) for processed data artifacts."""
    base = data_dir or DATA_DIR
    missing: list[str] = []
    for fname in REQUIRED_FILES:
        fpath = base / fname
        if not fpath.exists() or fpath.stat().st_size == 0:
            missing.append(fname)
    return (len(missing) == 0, missing)


def _read_csv_safe(path: Path) -> pd.DataFrame:
    """Read UTF-8 / UTF-8-SIG processed CSV cleanly."""
    return pd.read_csv(path, encoding="utf-8-sig")


@st.cache_data(show_spinner=False)
def load_monthly_trend(data_dir_str: str = str(DATA_DIR)) -> pd.DataFrame:
    df = _read_csv_safe(Path(data_dir_str) / "monthly_trend.csv")
    df["year"] = pd.to_numeric(df["year"], errors="coerce").fillna(0).astype(int)
    df["month"] = pd.to_numeric(df["month"], errors="coerce").fillna(0).astype(int)
    df["is_seoul"] = _to_bool_series(df["is_seoul"])
    for col in ("station_count", "paid_board", "free_board", "paid_alight", "free_alight", "total_board", "total_ridership"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(np.int64)
    if "total_board" not in df.columns:
        df["total_board"] = df["paid_board"] + df["free_board"]
    df["free_ratio_pct"] = np.where(
        df["total_board"] > 0, df["free_board"] / df["total_board"] * 100.0, 0.0
    )
    df["year_month"] = df["year_month"].astype(str)
    df["line_name"] = df["line_name"].astype(str)
    return df.sort_values(["year", "month", "line_name"]).reset_index(drop=True)


@st.cache_data(show_spinner=False)
def load_station_yearly(data_dir_str: str = str(DATA_DIR)) -> pd.DataFrame:
    df = _read_csv_safe(Path(data_dir_str) / "station_yearly.csv")
    df["year"] = pd.to_numeric(df["year"], errors="coerce").fillna(0).astype(int)
    df["months_covered"] = (
        pd.to_numeric(df.get("months_covered", 12), errors="coerce").fillna(12).clip(lower=1).astype(int)
    )
    df["is_seoul"] = _to_bool_series(df["is_seoul"])
    df["is_transfer"] = _to_bool_series(df["is_transfer"])
    df["line_name"] = df["line_name"].astype(str)
    df["station_name"] = df["station_name"].astype(str)
    if "raw_station_name" not in df.columns:
        df["raw_station_name"] = df["station_name"]
    if "station_key" not in df.columns:
        df["station_key"] = df["line_name"] + "|" + df["station_name"]
    df["district"] = df["district"].fillna("서울외").astype(str)
    df["zone_type"] = df["zone_type"].fillna("서울외").astype(str)

    int_cols = ("line_count", "paid_board", "free_board", "paid_alight", "free_alight", "total_board")
    for col in int_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(np.int64)
    if "total_board" not in df.columns:
        df["total_board"] = df["paid_board"] + df["free_board"]

    float_cols = (
        "lat",
        "lon",
        "avg_monthly_board",
        "avg_monthly_free",
        "free_ratio_pct",
        "ln_monthly_board",
        "district_total_pop",
        "district_senior_pop",
        "district_senior_rate_pct",
        "district_senior_65_69_share_pct",
    )
    for col in float_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        else:
            df[col] = np.nan

    df["avg_monthly_board"] = df["total_board"] / df["months_covered"]
    df["avg_monthly_free"] = df["free_board"] / df["months_covered"]
    df["free_ratio_pct"] = np.where(
        df["total_board"] > 0, df["free_board"] / df["total_board"] * 100.0, np.nan
    )
    df["ln_monthly_board"] = np.log(
        df["avg_monthly_board"].where(df["avg_monthly_board"] > 0)
    )
    return df


@st.cache_data(show_spinner=False)
def load_hourly_profile(data_dir_str: str = str(DATA_DIR)) -> pd.DataFrame:
    df = _read_csv_safe(Path(data_dir_str) / "hourly_profile.csv")
    df["line_name"] = df["line_name"].astype(str)
    df["day_type"] = df.get("day_type", "전체").astype(str)
    df["hour"] = pd.to_numeric(df["hour"], errors="coerce").fillna(0).astype(int)
    if "hour_label" not in df.columns:
        df["hour_label"] = df["hour"].apply(lambda h: "24시+" if h >= 24 else f"{h:02d}시")
    for col in ("paid_board", "free_board", "total_board", "days_covered"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(np.int64)
    if "total_board" not in df.columns:
        df["total_board"] = df["paid_board"] + df["free_board"]
    df["free_ratio_pct"] = np.where(
        df["total_board"] > 0, df["free_board"] / df["total_board"] * 100.0, 0.0
    )
    return df.sort_values(["line_name", "day_type", "hour"]).reset_index(drop=True)


@st.cache_data(show_spinner=False)
def load_hourly_station_profile(data_dir_str: str = str(DATA_DIR)) -> pd.DataFrame | None:
    path = Path(data_dir_str) / "hourly_station_profile.csv"
    if not path.exists() or path.stat().st_size == 0:
        return None
    df = _read_csv_safe(path)
    df["line_name"] = df["line_name"].astype(str)
    df["station_name"] = df["station_name"].astype(str)
    for col in ("paid_board", "free_board"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(np.int64)
    if "free_ratio_pct" in df.columns:
        df["free_ratio_pct"] = pd.to_numeric(df["free_ratio_pct"], errors="coerce")
    return df


@st.cache_data(show_spinner=False)
def load_district_yearly(data_dir_str: str = str(DATA_DIR)) -> pd.DataFrame:
    df = _read_csv_safe(Path(data_dir_str) / "district_yearly.csv")
    df["year"] = pd.to_numeric(df["year"], errors="coerce").fillna(0).astype(int)
    df["district"] = df["district"].astype(str)
    df["zone_type"] = df["zone_type"].astype(str)
    for col in df.columns:
        if col not in ("year", "district", "zone_type"):
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


@st.cache_data(show_spinner=False)
def load_geojson(data_dir_str: str = str(DATA_DIR)) -> dict[str, Any]:
    with (Path(data_dir_str) / "seoul_districts_geojson.json").open("r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data(show_spinner=False)
def load_metadata(data_dir_str: str = str(DATA_DIR)) -> dict[str, Any]:
    with (Path(data_dir_str) / "metadata.json").open("r", encoding="utf-8") as f:
        return json.load(f)


def load_all_data(data_dir: Path | None = None) -> dict[str, Any]:
    """Load all cached processed datasets into a unified dictionary."""
    d_str = str(data_dir or DATA_DIR)
    return {
        "monthly": load_monthly_trend(d_str),
        "station": load_station_yearly(d_str),
        "hourly": load_hourly_profile(d_str),
        "hourly_station": load_hourly_station_profile(d_str),
        "district": load_district_yearly(d_str),
        "geojson": load_geojson(d_str),
        "metadata": load_metadata(d_str),
    }


# ---------------------------------------------------------------------------
# Pure Filtering & Summary Helpers (Shared with independent verification)
# ---------------------------------------------------------------------------
def get_available_lines_ordered(station_df: pd.DataFrame) -> list[str]:
    """Return sorted line names with Seoul 1-9 lines first."""
    all_lines = sorted(station_df["line_name"].dropna().unique().tolist())
    priority = [f"{i}호선" for i in range(1, 10)]
    ordered = [ln for ln in priority if ln in all_lines]
    ordered.extend([ln for ln in all_lines if ln not in ordered])
    return ordered


def filter_station_view(
    station_df: pd.DataFrame,
    year: int,
    lines: list[str],
    seoul_only: bool = True,
    zones: list[str] | None = None,
    transfer_mode: str = "전체",
) -> pd.DataFrame:
    """Create the single canonical `view` DataFrame driving all tabs & downloads."""
    active_zones = SEOUL_ZONES if zones is None else zones
    if station_df.empty or not lines or not active_zones:
        return station_df.iloc[0:0].copy()

    mask = (station_df["year"] == int(year)) & (station_df["line_name"].isin(lines))
    if seoul_only:
        mask &= station_df["is_seoul"]
    mask &= station_df["zone_type"].isin(active_zones)

    if transfer_mode == "환승역만":
        mask &= station_df["is_transfer"]
    elif transfer_mode == "비환승역만":
        mask &= ~station_df["is_transfer"]

    return station_df.loc[mask].copy().reset_index(drop=True)


def filter_monthly_view(
    monthly_df: pd.DataFrame,
    lines: list[str],
    seoul_only: bool,
) -> pd.DataFrame:
    """Aggregate monthly_trend.csv consistently with global line & region filters."""
    if monthly_df.empty or not lines:
        return pd.DataFrame(
            columns=["year_month", "year", "month", "paid_board", "free_board", "total_board", "free_ratio_pct"]
        )
    mask = monthly_df["line_name"].isin(lines)
    if seoul_only:
        mask &= monthly_df["is_seoul"]
    sub = monthly_df.loc[mask]
    if sub.empty:
        return pd.DataFrame(
            columns=["year_month", "year", "month", "paid_board", "free_board", "total_board", "free_ratio_pct"]
        )
    agg = (
        sub.groupby(["year_month", "year", "month"], as_index=False)[
            ["paid_board", "free_board", "total_board"]
        ]
        .sum()
        .sort_values(["year", "month"])
        .reset_index(drop=True)
    )
    agg["free_ratio_pct"] = np.where(
        agg["total_board"] > 0, agg["free_board"] / agg["total_board"] * 100.0, 0.0
    )
    return agg


def filter_hourly_view(
    hourly_df: pd.DataFrame,
    lines: list[str],
    day_type: str = "전체",
) -> tuple[pd.DataFrame, list[str]]:
    """Aggregate hourly_profile.csv for selected lines & day_type.

    Returns (hourly_agg_df, matched_lines). If none of the selected lines are covered
    in hourly_profile (e.g. user selected only 9호선), returns empty df and [].
    """
    if hourly_df.empty or not lines:
        return pd.DataFrame(), []

    covered = [ln for ln in lines if ln in set(hourly_df["line_name"].unique())]
    if not covered:
        return pd.DataFrame(), []

    sub = hourly_df[hourly_df["line_name"].isin(covered)].copy()
    available_day_types = set(sub["day_type"].unique())
    if day_type != "전체" and day_type in available_day_types:
        sub = sub[sub["day_type"] == day_type]

    agg = (
        sub.groupby(["hour", "hour_label"], as_index=False)[["paid_board", "free_board", "total_board"]]
        .sum()
        .sort_values("hour")
        .reset_index(drop=True)
    )
    agg["free_ratio_pct"] = np.where(
        agg["total_board"] > 0, agg["free_board"] / agg["total_board"] * 100.0, 0.0
    )
    paid_sum = float(agg["paid_board"].sum())
    free_sum = float(agg["free_board"].sum())
    agg["paid_share_pct"] = np.where(paid_sum > 0, agg["paid_board"] / paid_sum * 100.0, 0.0)
    agg["free_share_pct"] = np.where(free_sum > 0, agg["free_board"] / free_sum * 100.0, 0.0)
    return agg, covered


def compute_iqr_stats(series: pd.Series) -> dict[str, float]:
    """Compute mean, median, Q1, Q3, IQR, and Q3+1.5*IQR upper fence."""
    clean = pd.to_numeric(series, errors="coerce").dropna()
    if clean.empty:
        return {
            "count": 0.0,
            "mean": float("nan"),
            "std": float("nan"),
            "min": float("nan"),
            "q1": float("nan"),
            "median": float("nan"),
            "q3": float("nan"),
            "max": float("nan"),
            "iqr": float("nan"),
            "upper_fence": float("nan"),
            "lower_fence": float("nan"),
        }
    q1 = float(clean.quantile(0.25))
    med = float(clean.quantile(0.50))
    q3 = float(clean.quantile(0.75))
    iqr = q3 - q1
    return {
        "count": float(len(clean)),
        "mean": float(clean.mean()),
        "std": float(clean.std(ddof=1)) if len(clean) > 1 else 0.0,
        "min": float(clean.min()),
        "q1": q1,
        "median": med,
        "q3": q3,
        "max": float(clean.max()),
        "iqr": iqr,
        "upper_fence": q3 + 1.5 * iqr,
        "lower_fence": max(0.0, q1 - 1.5 * iqr),
    }


def compute_kpis(
    view: pd.DataFrame,
    prev_view: pd.DataFrame | None = None,
    base_fare_krw: int = 1550,
) -> dict[str, Any]:
    """Compute the 4 dynamic top KPIs strictly from the filtered `view`."""
    total_paid = int(view["paid_board"].sum())
    total_free = int(view["free_board"].sum())
    total_board = total_paid + total_free
    free_ratio_pct = (total_free / total_board * 100.0) if total_board > 0 else 0.0

    months_covered = int(view["months_covered"].max()) if not view.empty else 12
    months_covered = max(1, months_covered)
    avg_monthly_free = total_free / months_covered
    avg_monthly_total = total_board / months_covered
    annualized_free = total_free * (12.0 / months_covered)

    # Boarding-based fare equivalent in 억원 (1e8 KRW) — prevents double counting alighting
    est_fare_eok = total_free * float(base_fare_krw) / 1e8
    annualized_fare_eok = annualized_free * float(base_fare_krw) / 1e8

    iqr_stats = compute_iqr_stats(view["free_ratio_pct"])
    outlier_mask = view["free_ratio_pct"] > iqr_stats["upper_fence"]
    outlier_count = int(outlier_mask.sum())

    prev_free_ratio_pct: float | None = None
    free_ratio_delta_pp: float | None = None
    free_vol_delta_pct: float | None = None

    if prev_view is not None and not prev_view.empty:
        p_paid = int(prev_view["paid_board"].sum())
        p_free = int(prev_view["free_board"].sum())
        p_tot = p_paid + p_free
        p_months = max(1, int(prev_view["months_covered"].max()))
        if p_tot > 0:
            prev_free_ratio_pct = p_free / p_tot * 100.0
            free_ratio_delta_pp = free_ratio_pct - prev_free_ratio_pct
        p_monthly_free = p_free / p_months
        if p_monthly_free > 0:
            free_vol_delta_pct = (avg_monthly_free - p_monthly_free) / p_monthly_free * 100.0

    return {
        "station_count": int(len(view)),
        "months_covered": months_covered,
        "total_paid": total_paid,
        "total_free": total_free,
        "total_board": total_board,
        "free_ratio_pct": free_ratio_pct,
        "prev_free_ratio_pct": prev_free_ratio_pct,
        "free_ratio_delta_pp": free_ratio_delta_pp,
        "avg_monthly_free": avg_monthly_free,
        "avg_monthly_total": avg_monthly_total,
        "annualized_free": annualized_free,
        "free_vol_delta_pct": free_vol_delta_pct,
        "est_fare_eok": est_fare_eok,
        "annualized_fare_eok": annualized_fare_eok,
        "median_ratio": iqr_stats["median"],
        "mean_ratio": iqr_stats["mean"],
        "q1_ratio": iqr_stats["q1"],
        "q3_ratio": iqr_stats["q3"],
        "iqr_ratio": iqr_stats["iqr"],
        "upper_fence": iqr_stats["upper_fence"],
        "min_ratio": iqr_stats["min"],
        "max_ratio": iqr_stats["max"],
        "outlier_count": outlier_count,
    }


def to_csv_utf8_sig(df: pd.DataFrame) -> bytes:
    """Serialize DataFrame to Excel-compatible Korean UTF-8-SIG bytes."""
    return df.to_csv(index=False).encode("utf-8-sig")
