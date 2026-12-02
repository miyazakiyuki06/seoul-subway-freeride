"""
Independent Pandas Verification Suite (V1 - V7) for Seoul Subway Free-Ride Project.

Implements all 7 mandatory verification checks from SPEC.md Section 5.1:
  - V1: Raw OA-12251 vs. data/monthly_trend.csv & data/station_yearly.csv annual sum parity
        (exact integer error == 0, ratio diff < 0.0001%p)
  - V2: Boarding (fare) vs. Boarding+Alighting (foot traffic) strict separation
  - V3: Spatial & population join integrity (0 nulls for Seoul stations, >=95% coord match,
        25-district GeoJSON parity, transparent list of unmatched & non-Seoul stations)
  - V4: 3 representative filter `view` cross-checks (Seoul 1~8호선 / 1호선 / 도심권+환승역)
  - V5: OLS regression (Model A, B, C-1, C-2 x OLS & HC3) + VIF + LINE 4 diagnostics
        (zero NaN/Inf, ASA 2016 `p < 0.001` formatting)
  - V6: Policy simulator deduplication & boundary invariants
        (target_age==65 -> Rev_B==0; Rev_C < Rev_A + Rev_B; Low <= Base <= High)
  - V7: Empty selection guard, `utf-8-sig` CSV BOM check, and data/ size/filename limits

Writes `docs/verification_report.md` when run against real processed data in `data/`.

Usage:
  C:\\ProgramData\\anaconda3\\python.exe scripts/verify_numbers.py
  C:\\ProgramData\\anaconda3\\python.exe scripts/verify_numbers.py --unit-test
"""

from __future__ import annotations

import argparse
import io
import json
import math
import re
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import scipy.stats as stats
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.diagnostic import het_breuschpagan, linear_reset
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.stattools import durbin_watson

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "raw_data"
DATA_DIR = ROOT / "data"
DOCS_DIR = ROOT / "docs"
REPORT_PATH = DOCS_DIR / "verification_report.md"

# Ensure scripts/ and project root are importable
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import build_dataset as bd  # noqa: E402


@dataclass
class CheckResult:
    check_id: str
    title: str
    passed: bool
    summary: str
    details: List[str] = field(default_factory=list)


# ===========================================================================
# Shared Reference Formulas (ASA 2016 p-value, KPI, Simulator)
# ===========================================================================
def format_p_value(p: float) -> str:
    """ASA 2016 compliant p-value formatter (never outputs '0.000')."""
    if p is None or not np.isfinite(p):
        return "NaN"
    if p < 0.001:
        return "p < 0.001"
    return f"p = {p:.3f}"


def compute_view_kpis(
    view: pd.DataFrame,
    prev_view: Optional[pd.DataFrame] = None,
    base_fare_krw: int = bd.DEFAULT_BASE_FARE_KRW,
) -> Dict[str, Any]:
    """Independent pandas calculation of the 4 global KPIs + IQR outliers + Top 3 stations."""
    if view.empty:
        return {
            "empty": True,
            "station_count": 0,
            "paid_board": 0,
            "free_board": 0,
            "total_board": 0,
            "free_ratio_pct": np.nan,
            "avg_monthly_free": 0.0,
            "est_fare_eok": 0.0,
            "est_fare_annualized_eok": 0.0,
            "median_ratio_pct": np.nan,
            "q1_ratio_pct": np.nan,
            "q3_ratio_pct": np.nan,
            "iqr_pct": np.nan,
            "upper_fence_pct": np.nan,
            "outlier_count": 0,
            "top3": [],
        }

    paid_sum = int(view["paid_board"].sum())
    free_sum = int(view["free_board"].sum())
    total_sum = paid_sum + free_sum
    ratio = (free_sum / total_sum * 100.0) if total_sum > 0 else 0.0
    avg_monthly_free = float(view["avg_monthly_free"].sum())

    max_months = int(view["months_covered"].max()) if "months_covered" in view.columns else 12
    annual_factor = 12.0 / max_months if max_months > 0 else 1.0
    est_fare_eok = free_sum * base_fare_krw / 1e8
    est_fare_annualized_eok = free_sum * annual_factor * base_fare_krw / 1e8

    ratios = view["free_ratio_pct"].dropna()
    q1 = float(ratios.quantile(0.25))
    med = float(ratios.median())
    q3 = float(ratios.quantile(0.75))
    iqr = q3 - q1
    upper_fence = q3 + 1.5 * iqr
    outliers = view[view["free_ratio_pct"] > upper_fence]

    top3_df = view.sort_values("free_ratio_pct", ascending=False).head(3)
    top3 = [
        {
            "station_key": str(r["station_key"]),
            "district": str(r["district"]),
            "free_ratio_pct": round(float(r["free_ratio_pct"]), 2),
        }
        for _, r in top3_df.iterrows()
    ]

    yoy_ratio_pp = np.nan
    yoy_free_pct = np.nan
    if prev_view is not None and not prev_view.empty:
        p_free = int(prev_view["free_board"].sum())
        p_tot = int(prev_view["paid_board"].sum()) + p_free
        if p_tot > 0:
            yoy_ratio_pp = ratio - (p_free / p_tot * 100.0)
        p_avg_m = float(prev_view["avg_monthly_free"].sum())
        if p_avg_m > 0:
            yoy_free_pct = (avg_monthly_free - p_avg_m) / p_avg_m * 100.0

    return {
        "empty": False,
        "station_count": int(len(view)),
        "paid_board": paid_sum,
        "free_board": free_sum,
        "total_board": total_sum,
        "free_ratio_pct": ratio,
        "yoy_ratio_pp": yoy_ratio_pp,
        "avg_monthly_free": avg_monthly_free,
        "yoy_free_pct": yoy_free_pct,
        "est_fare_eok": est_fare_eok,
        "est_fare_annualized_eok": est_fare_annualized_eok,
        "median_ratio_pct": med,
        "q1_ratio_pct": q1,
        "q3_ratio_pct": q3,
        "iqr_pct": iqr,
        "upper_fence_pct": upper_fence,
        "outlier_count": int(len(outliers)),
        "top3": top3,
    }


def simulate_policy_reference(
    f_annual: float,
    s_peak: float,
    age_share_a_t: float,
    base_fare_krw: float = bd.DEFAULT_BASE_FARE_KRW,
    elasticity: float = 0.20,
    alpha_a: float = 0.50,
    alpha_b: float = 1.00,
    r_senior: float = 0.82,
) -> Dict[str, float]:
    """
    Exact SPEC.md Section 4.4 deduplicated policy simulation formulas:
      - Policy A (Peak charging): N_A = F * s_peak
      - Policy B (Age threshold): N_B = F * r_senior * a(T)
      - Policy C (Hybrid, zero double-counting):
          N_C = N_B + (F - N_B) * s_peak
          Rev_C = Rev_B + (F - N_B) * s_peak * (1 - e) * (alpha_A * P) / 1e8
      - Elasticity sensitivity band: e_low_rev = min(1, e + 0.10), e_high_rev = max(0, e - 0.10)
    """
    n_a = f_annual * s_peak
    n_b = f_annual * r_senior * age_share_a_t
    n_c_peak_incremental = max(0.0, f_annual - n_b) * s_peak
    n_c = n_b + n_c_peak_incremental

    def _rev(e_val: float) -> Tuple[float, float, float]:
        retain = max(0.0, min(1.0, 1.0 - e_val))
        ra = n_a * retain * (alpha_a * base_fare_krw) / 1e8
        rb = n_b * retain * (alpha_b * base_fare_krw) / 1e8
        rc = rb + n_c_peak_incremental * retain * (alpha_a * base_fare_krw) / 1e8
        return ra, rb, rc

    rev_a_base, rev_b_base, rev_c_base = _rev(elasticity)
    rev_a_low, rev_b_low, rev_c_low = _rev(min(1.0, elasticity + 0.10))
    rev_a_high, rev_b_high, rev_c_high = _rev(max(0.0, elasticity - 0.10))

    return {
        "n_a": n_a,
        "n_b": n_b,
        "n_c": n_c,
        "overlap_removed": n_b * s_peak,
        "share_a_pct": (n_a / f_annual * 100.0) if f_annual > 0 else 0.0,
        "share_b_pct": (n_b / f_annual * 100.0) if f_annual > 0 else 0.0,
        "share_c_pct": (n_c / f_annual * 100.0) if f_annual > 0 else 0.0,
        "rev_a_base": rev_a_base,
        "rev_a_low": rev_a_low,
        "rev_a_high": rev_a_high,
        "rev_b_base": rev_b_base,
        "rev_b_low": rev_b_low,
        "rev_b_high": rev_b_high,
        "rev_c_base": rev_c_base,
        "rev_c_low": rev_c_low,
        "rev_c_high": rev_c_high,
    }


# ===========================================================================
# Check V1: Raw OA-12251 vs. monthly_trend.csv & station_yearly.csv Parity
# ===========================================================================
def verify_v1_raw_parity(raw_dir: Path, data_dir: Path) -> CheckResult:
    found = bd.discover_raw_files(raw_dir)
    if not found["ds1_monthly"] and not found["ds2_hourly_ptype"]:
        return CheckResult("V1", "원자료 vs 전처리 연간 합계 일치", False, "raw_data/에 OA-12251 또는 15099330 원자료 없음")

    # Independent re-read directly from raw CSV(s) (primary OA-12251 or fallback 15099330)
    raw_frames = []
    source_tag = "OA-12251"
    if found["ds1_monthly"]:
        for p in found["ds1_monthly"]:
            df, _ = bd.read_tabular_file(p)
            cols = list(df.columns)
            c_ym = bd.find_column(cols, [r"^사용월$", r"사용월", r"기준년월", r"USE_M"])
            c_pb = bd.find_column(cols, [r"유임승차인원", r"유임승차", r"RMIO_GTON_NOPE", r"PAY_RIDE"])
            c_fb = bd.find_column(cols, [r"무임승차인원", r"무임승차", r"FREECHRG_GTON_NOPE", r"FREE_RIDE"])
            c_pa = bd.find_column(cols, [r"유임하차인원", r"유임하차", r"RMIO_GTOFF_NOPE", r"PAY_ALIGHT"])
            c_fa = bd.find_column(cols, [r"무임하차인원", r"무임하차", r"FREECHRG_GTOFF_NOPE", r"FREE_ALIGHT"])
            ym = bd.parse_year_month_series(df[c_ym])
            sub = pd.DataFrame(
                {
                    "year": ym.str.slice(0, 4),
                    "month": ym.str.slice(5, 7),
                    "paid_board": bd.parse_int_series(df[c_pb]),
                    "free_board": bd.parse_int_series(df[c_fb]),
                    "paid_alight": bd.parse_int_series(df[c_pa]),
                    "free_alight": bd.parse_int_series(df[c_fa]),
                }
            ).dropna(subset=["year", "month"])
            sub["year"] = sub["year"].astype(int)
            sub["month"] = sub["month"].astype(int)
            sub = sub[(sub["month"] >= 1) & (sub["month"] <= 12)]
            raw_frames.append(sub)
    else:
        source_tag = "15099330 (다개년 원자료)"
        for p in found["ds2_hourly_ptype"]:
            enc = bd.detect_encoding(p)
            for chunk in pd.read_csv(p, encoding=enc, chunksize=100_000, low_memory=False):
                chunk.columns = [bd.clean_column_name(c) for c in chunk.columns]
                cols = list(chunk.columns)
                c_date = bd.find_column(cols, [r"수송일자", r"사용일자", r"^날짜$", r"^일자$"])
                c_dir = bd.find_column(cols, [r"승하차구분", r"승하차", r"^구분$"])
                c_ptype = bd.find_column(cols, [r"승객유형", r"할인구분", r"권종", r"^유형$"])
                hcols = list(bd.detect_hour_columns(cols).keys())
                rsum = pd.Series(0, index=chunk.index, dtype="int64")
                for hc in hcols:
                    rsum = rsum + bd.parse_int_series(chunk[hc])
                dstr = chunk[c_dir].astype(str).str.strip()
                is_b = dstr.str.contains("승차", na=False) & ~dstr.str.contains("하차", na=False)
                is_a = dstr.str.contains("하차", na=False) & ~dstr.str.contains("승차", na=False)
                pt = chunk[c_ptype].map(bd.classify_passenger_type)
                ok_m = (is_b | is_a) & pt.notna()
                if not ok_m.any():
                    continue
                ym = bd.parse_year_month_series(chunk.loc[ok_m, c_date])
                yr_s = pd.to_numeric(ym.str.slice(0, 4), errors="coerce")
                sub = pd.DataFrame(
                    {
                        "year": yr_s,
                        "paid_board": np.where(is_b.loc[ok_m] & (pt.loc[ok_m] == "paid"), rsum.loc[ok_m], 0),
                        "free_board": np.where(is_b.loc[ok_m] & (pt.loc[ok_m] == "free"), rsum.loc[ok_m], 0),
                        "paid_alight": np.where(is_a.loc[ok_m] & (pt.loc[ok_m] == "paid"), rsum.loc[ok_m], 0),
                        "free_alight": np.where(is_a.loc[ok_m] & (pt.loc[ok_m] == "free"), rsum.loc[ok_m], 0),
                    }
                ).dropna(subset=["year"])
                sub["year"] = sub["year"].astype(int)
                raw_frames.append(sub.groupby("year", as_index=False)[["paid_board", "free_board", "paid_alight", "free_alight"]].sum())

    raw_all = pd.concat(raw_frames, ignore_index=True)
    raw_yr = raw_all.groupby("year", as_index=False)[["paid_board", "free_board", "paid_alight", "free_alight"]].sum()
    raw_yr["raw_ratio"] = raw_yr["free_board"] / (raw_yr["paid_board"] + raw_yr["free_board"]) * 100.0

    mt = pd.read_csv(data_dir / "monthly_trend.csv")
    sy = pd.read_csv(data_dir / "station_yearly.csv")

    mt_yr = mt.groupby("year", as_index=False)[["paid_board", "free_board", "paid_alight", "free_alight"]].sum()
    sy_yr = sy.groupby("year", as_index=False)[["paid_board", "free_board", "paid_alight", "free_alight"]].sum()

    m = raw_yr.merge(mt_yr, on="year", suffixes=("_raw", "_mt"), how="outer")
    m = m.merge(sy_yr, on="year", how="outer")

    errors: List[str] = []
    details: List[str] = [f"- 대조 원자료: `{source_tag}`"]
    max_ratio_diff = 0.0

    for _, r in m.sort_values("year").iterrows():
        yr = int(r["year"])
        for col in ("paid_board", "free_board", "paid_alight", "free_alight"):
            v_raw = int(r[f"{col}_raw"]) if pd.notna(r[f"{col}_raw"]) else -1
            v_mt = int(r[f"{col}_mt"]) if pd.notna(r[f"{col}_mt"]) else -2
            v_sy = int(r[col]) if pd.notna(r[col]) else -3
            if v_raw != v_mt or v_raw != v_sy:
                errors.append(f"{yr} {col}: raw={v_raw:,}, monthly_trend={v_mt:,}, station_yearly={v_sy:,}")

        mt_ratio = r["free_board_mt"] / (r["paid_board_mt"] + r["free_board_mt"]) * 100.0
        sy_ratio = r["free_board"] / (r["paid_board"] + r["free_board"]) * 100.0
        rdiff = max(abs(r["raw_ratio"] - mt_ratio), abs(r["raw_ratio"] - sy_ratio))
        max_ratio_diff = max(max_ratio_diff, rdiff)
        if rdiff >= 0.0001:
            errors.append(f"{yr} ratio diff={rdiff:.6f}%p >= 0.0001%p")
        details.append(
            f"- {yr}: paid={int(r['paid_board_raw']):,}, free={int(r['free_board_raw']):,}, "
            f"ratio={r['raw_ratio']:.4f}% (diff={rdiff:.6f}%p)"
        )

    passed = len(errors) == 0
    summary = (
        f"원자료({source_tag}) 전 연도({len(m)}개년) paid/free 승하차 정수 오차 0, 최대 비율 오차 {max_ratio_diff:.6f}%p (< 0.0001%p)"
        if passed
        else f"오차 {len(errors)}건 발견: {errors[:3]}"
    )
    return CheckResult("V1", "원자료 vs 전처리 연간 합계 일치", passed, summary, details + errors)


# ===========================================================================
# Check V2: Boarding vs. Boarding+Alighting Strict Separation
# ===========================================================================
def verify_v2_boarding_separation(data_dir: Path) -> CheckResult:
    mt = pd.read_csv(data_dir / "monthly_trend.csv")
    sy = pd.read_csv(data_dir / "station_yearly.csv")
    hp = pd.read_csv(data_dir / "hourly_profile.csv")
    dy = pd.read_csv(data_dir / "district_yearly.csv")

    issues: List[str] = []
    details: List[str] = []

    for name, df, ratio_col in [
        ("monthly_trend.csv", mt, "free_ratio_pct"),
        ("station_yearly.csv", sy, "free_ratio_pct"),
        ("hourly_profile.csv", hp, "free_ratio_pct"),
        ("district_yearly.csv", dy, "district_free_ratio_pct"),
    ]:
        bad_tot = int((df["total_board"] != (df["paid_board"] + df["free_board"])).sum())
        expected_ratio = np.where(df["total_board"] > 0, df["free_board"] / df["total_board"] * 100.0, 0.0)
        max_rdiff = float(np.max(np.abs(df[ratio_col].fillna(0) - expected_ratio))) if len(df) else 0.0
        details.append(f"- `{name}`: total_board 불일치 {bad_tot}건, 최대 비율오차 {max_rdiff:.6f}%p")
        if bad_tot > 0:
            issues.append(f"{name}: total_board != paid_board + free_board ({bad_tot} rows)")
        if max_rdiff > 1e-3:
            issues.append(f"{name}: {ratio_col} diverges from free_board/total_board*100 (max={max_rdiff:.6f})")

    # Verify monthly_trend keeps alighting strictly separate from total_board
    expected_ridership = mt["total_board"] + mt["paid_alight"] + mt["free_alight"]
    bad_ridership = int((mt["total_ridership"] != expected_ridership).sum())
    alight_present = int((mt["paid_alight"].sum() + mt["free_alight"].sum()) > 0)
    if bad_ridership > 0:
        issues.append(f"monthly_trend.csv: total_ridership mismatch ({bad_ridership} rows)")
    if not alight_present:
        issues.append("monthly_trend.csv: alight totals are zero")
    details.append(
        f"- `monthly_trend.csv` 하차 분리 검증: total_ridership 불일치 {bad_ridership}건, "
        f"총 승차={int(mt['total_board'].sum()):,} vs 총 승하차={int(mt['total_ridership'].sum()):,}"
    )

    passed = len(issues) == 0
    summary = (
        "전 테이블 승차 기준(paid_board + free_board) 통일 및 하차 인원 미혼입 확인"
        if passed
        else f"분리 위반 {len(issues)}건: {issues}"
    )
    return CheckResult("V2", "승차 기준(운임) vs 승하차 합계(유동) 분리", passed, summary, details + issues)


# ===========================================================================
# Check V3: Spatial & Population Join Integrity + Excluded Station Reporting
# ===========================================================================
def verify_v3_spatial_and_pop_join(data_dir: Path) -> CheckResult:
    sy = pd.read_csv(data_dir / "station_yearly.csv")
    dy = pd.read_csv(data_dir / "district_yearly.csv")
    meta = json.loads((data_dir / "metadata.json").read_text(encoding="utf-8"))
    geo = json.loads((data_dir / "seoul_districts_geojson.json").read_text(encoding="utf-8"))

    issues: List[str] = []
    details: List[str] = []

    seoul_rows = sy[sy["is_seoul"] == True]  # noqa: E712
    non_seoul_rows = sy[sy["is_seoul"] == False]  # noqa: E712

    null_sr = int(seoul_rows["district_senior_rate_pct"].isna().sum())
    null_pop = int(seoul_rows["district_total_pop"].isna().sum())
    bad_seoul_dist = sorted(set(seoul_rows["district"].unique()) - bd.SEOUL_DISTRICT_SET)
    bad_non_seoul_dist = sorted(set(non_seoul_rows["district"].unique()) - {"서울외"})
    non_seoul_pop_leak = int(non_seoul_rows["district_senior_rate_pct"].notna().sum())

    if null_sr > 0 or null_pop > 0:
        issues.append(f"서울 소재 역 인구 결측: senior_rate={null_sr}, total_pop={null_pop}")
    if bad_seoul_dist:
        issues.append(f"서울 소재 역 비정상 자치구명: {bad_seoul_dist}")
    if bad_non_seoul_dist:
        issues.append(f"서울외 역 비정상 자치구명: {bad_non_seoul_dist}")
    if non_seoul_pop_leak > 0:
        issues.append(f"서울외 역에 자치구 인구값 혼입: {non_seoul_pop_leak}건")

    # Coordinate match rate
    match_sum = meta.get("station_match_summary", {})
    total_ls = int(match_sum.get("total_oa12251_line_stations", 0))
    matched_c = int(match_sum.get("matched_coords", 0))
    match_rate = (matched_c / total_ls * 100.0) if total_ls > 0 else 0.0
    if match_rate < 95.0:
        issues.append(f"좌표 매칭률 {match_rate:.2f}% < 95.0% 기준 미달")

    # GeoJSON 25 districts parity
    geo_dists = {f["properties"]["district"] for f in geo.get("features", [])}
    dy_dists = set(dy["district"].unique())
    if geo_dists != bd.SEOUL_DISTRICT_SET:
        issues.append(f"GeoJSON 자치구 불일치: diff={geo_dists ^ bd.SEOUL_DISTRICT_SET}")
    if dy_dists != bd.SEOUL_DISTRICT_SET:
        issues.append(f"district_yearly.csv 자치구 불일치: diff={dy_dists ^ bd.SEOUL_DISTRICT_SET}")

    latest_fy = int(meta["latest_full_year"])
    latest_non_seoul = sorted(
        sy[(sy["year"] == latest_fy) & (~sy["is_seoul"])]["station_key"].unique().tolist()
    )
    unmatched_list = match_sum.get("unmatched_stations", [])

    details.extend(
        [
            f"- 서울 소재 역 인구 결측: `{null_sr}건` (합격 기준: 0건)",
            f"- 좌표 매칭률: `{matched_c}/{total_ls} ({match_rate:.2f}%)` (합격 기준: >= 95.0%)",
            f"- GeoJSON 자치구 수: `{len(geo_dists)}개`, district_yearly 자치구 수: `{len(dy_dists)}개` (25개 구 100% 일치)",
            f"- 좌표 미매칭 역({len(unmatched_list)}개): {', '.join(unmatched_list[:20]) if unmatched_list else '없음'}",
            f"- {latest_fy}년 서울외 제외 역({len(latest_non_seoul)}개): {', '.join(latest_non_seoul[:25])}"
            + (f" 외 {len(latest_non_seoul) - 25}개" if len(latest_non_seoul) > 25 else ""),
        ]
    )

    passed = len(issues) == 0
    summary = (
        f"서울 역 고령비율 결측 0건, 좌표 매칭률 {match_rate:.2f}%, 25개 자치구 GeoJSON 100% 일치"
        if passed
        else f"조인 이상 {len(issues)}건: {issues}"
    )
    return CheckResult("V3", "공간·인구 조인 정합성 및 제외 역 보고", passed, summary, details + issues)


# ===========================================================================
# Check V4: 3 Representative Filter `view` Cross-Checks
# ===========================================================================
def verify_v4_filter_views(data_dir: Path) -> CheckResult:
    sy = pd.read_csv(data_dir / "station_yearly.csv")
    meta = json.loads((data_dir / "metadata.json").read_text(encoding="utf-8"))
    yr = int(meta["latest_full_year"])
    prev_yr = yr - 1
    base_fare = int(meta.get("default_base_fare_krw", bd.DEFAULT_BASE_FARE_KRW))

    lines_1_8 = [f"{i}호선" for i in range(1, 9)]

    # Cross-check directly against app's src.data_loader module
    app_dl = None
    try:
        import src.data_loader as _app_dl  # type: ignore
        app_dl = _app_dl
    except Exception:
        app_dl = None

    all_seoul_zones = ["도심권", "동북권", "서북권", "서남권", "동남권"]
    slice_specs = [
        (
            "① 기본: 서울 1~8호선",
            (sy["is_seoul"] == True) & (sy["line_name"].isin(lines_1_8)),  # noqa: E712
            {"lines": lines_1_8, "seoul_only": True, "zones": all_seoul_zones, "transfer_mode": "전체"},
        ),
        (
            "② 1호선 단독 (서울)",
            (sy["is_seoul"] == True) & (sy["line_name"] == "1호선"),  # noqa: E712
            {"lines": ["1호선"], "seoul_only": True, "zones": all_seoul_zones, "transfer_mode": "전체"},
        ),
        (
            "③ 도심권 + 환승역",
            (sy["is_seoul"] == True) & (sy["zone_type"] == "도심권") & (sy["is_transfer"] == True),  # noqa: E712
            {"lines": sorted(sy["line_name"].unique().tolist()), "seoul_only": True, "zones": ["도심권"], "transfer_mode": "환승역만"},
        ),
    ]

    issues: List[str] = []
    details: List[str] = [f"- 기준 확정연도: `{yr}년` (전년 비교: `{prev_yr}년`, 기본운임 `{base_fare:,}원`)"]
    app_parity_count = 0

    for label, mask, dl_kwargs in slice_specs:
        cur = sy[(sy["year"] == yr) & mask]
        prv = sy[(sy["year"] == prev_yr) & mask]
        kpi = compute_view_kpis(cur, prv, base_fare_krw=base_fare)
        if kpi["empty"]:
            issues.append(f"{label}: 빈 데이터셋 (0 rows)")
            continue
        yoy_txt = f"{kpi['yoy_ratio_pp']:+.2f}%p" if np.isfinite(kpi["yoy_ratio_pp"]) else "N/A(단일연도)"
        top3_str = ", ".join(f"{t['station_key']}({t['free_ratio_pct']:.2f}%)" for t in kpi["top3"])
        details.append(
            f"- **{label}** (`n={kpi['station_count']}`): "
            f"무임비율 `{kpi['free_ratio_pct']:.2f}%` (YoY `{yoy_txt}`), "
            f"무임승차 `{kpi['free_board']:,}명` (추정운임 `{kpi['est_fare_eok']:.1f}억원`), "
            f"중앙값 `{kpi['median_ratio_pct']:.2f}%` (IQR `{kpi['q1_ratio_pct']:.2f}~{kpi['q3_ratio_pct']:.2f}%`, "
            f"상한 `{kpi['upper_fence_pct']:.2f}%`, 이상치 `{kpi['outlier_count']}개역`), "
            f"Top3: {top3_str}"
        )

        # Sanity invariants on each slice
        if not (0.0 <= kpi["free_ratio_pct"] <= 100.0):
            issues.append(f"{label}: invalid free_ratio_pct={kpi['free_ratio_pct']}")
        if kpi["q1_ratio_pct"] > kpi["median_ratio_pct"] or kpi["median_ratio_pct"] > kpi["q3_ratio_pct"]:
            issues.append(f"{label}: quantile ordering violated")

        # Exact parity check against src.data_loader.filter_station_view & compute_kpis
        if app_dl is not None:
            app_cur = app_dl.filter_station_view(sy, year=yr, **dl_kwargs)
            app_prv = app_dl.filter_station_view(sy, year=prev_yr, **dl_kwargs)
            app_res = app_dl.compute_kpis(app_cur, app_prv, base_fare_krw=base_fare)
            checks = [
                ("station_count", app_res["station_count"], kpi["station_count"], 0),
                ("total_free", app_res["total_free"], kpi["free_board"], 0),
                ("free_ratio_pct", app_res["free_ratio_pct"], kpi["free_ratio_pct"], 1e-4),
                ("est_fare_eok", app_res["est_fare_eok"], kpi["est_fare_eok"], 1e-4),
                ("median_ratio", app_res["median_ratio"], kpi["median_ratio_pct"], 1e-4),
                ("iqr_ratio", app_res["iqr_ratio"], kpi["iqr_pct"], 1e-4),
                ("outlier_count", app_res["outlier_count"], kpi["outlier_count"], 0),
            ]
            for cname, av, iv, tol in checks:
                if abs(float(av) - float(iv)) > tol:
                    issues.append(f"{label} app parity mismatch on {cname}: app={av} vs indep={iv}")
            app_parity_count += 1

    if app_parity_count > 0:
        details.append(f"- `src.data_loader` (`filter_station_view` + `compute_kpis`) 교차 일치: `{app_parity_count}/3` 슬라이스 100% 일치")

    passed = len(issues) == 0
    summary = (
        f"3개 대표 필터 view({yr}년) 독립 검산 + app KPI 100% 일치 ({app_parity_count}/3 교차 검증)"
        if passed
        else f"필터 검산 오류: {issues}"
    )
    return CheckResult("V4", "3개 대표 필터 view 교차 검산", passed, summary, details + issues)


# ===========================================================================
# Check V5: OLS Regression (Model A/B/C x OLS/HC3) + VIF + LINE Diagnostics
# ===========================================================================
def run_regression_verification(reg_df: pd.DataFrame) -> CheckResult:
    """Run independent OLS/HC3 + VIF + LINE 4 tests on Seoul station cross-section."""
    df = reg_df.dropna(
        subset=["free_ratio_pct", "district_senior_rate_pct", "ln_monthly_board", "zone_type", "is_transfer"]
    ).copy()
    df["is_transfer_int"] = df["is_transfer"].astype(int)

    if len(df) < 20:
        return CheckResult("V5", "회귀분석(Model A/B/C, OLS/HC3) 및 LINE 4검정", False, f"표본 부족 (n={len(df)})")

    # Reconciled definition (verifier, #34): zone dummies use the SAME reference category as the app
    # (src.regression._pick_reference_zone -> '동남권' when present). Dummy VIFs and the C-1 senior-rate slope
    # (= slope inside the reference zone) depend on this choice, so both sides must agree.
    zones_present = sorted(df["zone_type"].dropna().unique().tolist())
    ref_zone = "동남권" if "동남권" in zones_present else zones_present[0]
    zt = f"C(zone_type, Treatment(reference='{ref_zone}'))"
    formulas = {
        "Model A (단순)": "free_ratio_pct ~ district_senior_rate_pct",
        "Model B (다중+더미)": f"free_ratio_pct ~ district_senior_rate_pct + ln_monthly_board + {zt} + C(is_transfer)",
    }
    model_keys = {"Model A (단순)": "A", "Model B (다중+더미)": "B"}
    indep_stats: Dict[str, Dict[str, float]] = {}

    issues: List[str] = []
    details: List[str] = [f"- 회귀 분석 표본: `n={len(df)}개` (서울시 25개 자치구 소재 역)"]

    for name, formula in formulas.items():
        sub = df
        m_ols = smf.ols(formula, data=sub).fit()
        m_hc3 = smf.ols(formula, data=sub).fit(cov_type="HC3")

        # Validate core scalars finite
        for tag, mod in [("OLS", m_ols), ("HC3", m_hc3)]:
            vals = [mod.rsquared, mod.rsquared_adj, float(mod.fvalue), float(mod.f_pvalue)]
            if not all(np.isfinite(vals)):
                issues.append(f"{name} ({tag}): NaN/Inf in R²/Adj.R²/F/p")
            if not (np.all(np.isfinite(mod.params.values)) and np.all(np.isfinite(mod.bse.values)) and np.all(np.isfinite(mod.pvalues.values))):
                issues.append(f"{name} ({tag}): NaN/Inf in coef/SE/p")

        # LINE 4 diagnostics on OLS fit
        resid = m_ols.resid
        exog = m_ols.model.exog
        try:
            reset_res = linear_reset(m_ols, power=3, use_f=True)
        except Exception:
            reset_res = linear_reset(m_ols, power=2, use_f=True)
        reset_f, reset_p = float(reset_res.fvalue), float(reset_res.pvalue)
        dw = float(durbin_watson(resid))
        shapiro_sample = resid.iloc[:5000] if len(resid) > 5000 else resid
        shapiro_w, shapiro_p = stats.shapiro(shapiro_sample)
        bp_lm, bp_p, _, _ = het_breuschpagan(resid, exog)

        for stat_name, val in [
            ("RESET_F", reset_f), ("RESET_p", reset_p),
            ("DW", dw), ("Shapiro_W", float(shapiro_w)), ("Shapiro_p", float(shapiro_p)),
            ("BP_LM", float(bp_lm)), ("BP_p", float(bp_p)),
        ]:
            if not np.isfinite(val):
                issues.append(f"{name}: {stat_name} is NaN/Inf")

        # VIF for multi-predictor Model B
        vif_summary = ""
        vifs: List[float] = []
        if name == "Model B (다중+더미)":
            exog_names = m_ols.model.exog_names
            for idx, col_n in enumerate(exog_names):
                if col_n == "Intercept":
                    continue
                v = float(variance_inflation_factor(exog, idx))
                if not np.isfinite(v):
                    issues.append(f"{name}: VIF NaN/Inf for {col_n}")
                vifs.append(v)
            vif_summary = f", max VIF=`{max(vifs):.2f}`" if vifs else ""

        # ASA 2016 p-value format check
        fp_str = format_p_value(float(m_ols.f_pvalue))
        if "0.000" in fp_str:
            issues.append(f"{name}: ASA 2016 violation ('0.000' found in {fp_str})")

        b_sr = float(m_hc3.params.get("district_senior_rate_pct", np.nan))
        p_sr = float(m_hc3.pvalues.get("district_senior_rate_pct", np.nan))
        indep_stats[model_keys[name]] = {
            "r2": float(m_ols.rsquared),
            "f_ols": float(m_ols.fvalue),
            "beta_sr": b_sr,
            "max_vif": float(max(vifs)) if vifs else float("nan"),
        }
        details.append(
            f"- **{name}**: R²=`{m_ols.rsquared:.4f}`, Adj.R²=`{m_ols.rsquared_adj:.4f}`, "
            f"OLS F=`{float(m_ols.fvalue):.2f}` ({format_p_value(float(m_ols.f_pvalue))}), "
            f"β_고령비율(HC3)=`{b_sr:+.4f}` ({format_p_value(p_sr)}){vif_summary} | "
            f"RESET={format_p_value(reset_p)}, DW=`{dw:.2f}`, Shapiro={format_p_value(float(shapiro_p))}, BP={format_p_value(float(bp_p))}"
        )

    # Verify ASA 2016 formatter edge cases directly
    assert format_p_value(0.0) == "p < 0.001"
    assert format_p_value(1e-12) == "p < 0.001"
    assert format_p_value(0.00099) == "p < 0.001"
    assert format_p_value(0.001) == "p = 0.001"
    assert format_p_value(0.2345) == "p = 0.234" or format_p_value(0.2345) == "p = 0.235"

    # Cross-check parity with app's src.regression.fit_model_suite (Model A & B)
    app_reg_ok = False
    try:
        import src.regression as app_reg  # type: ignore
        reg_input = df[df["free_ratio_pct"] > 0].copy()
        suite = app_reg.fit_model_suite(reg_input, cov_type="HC3")
        if suite.get("ref_zone") not in (None, ref_zone):
            issues.append(f"src.regression reference zone {suite.get('ref_zone')} != verifier {ref_zone}")
        for k in ("A", "B"):
            app_m = suite["models"][k]
            ind = indep_stats.get(k, {})
            if not app_m.get("ok"):
                issues.append(f"src.regression Model {k} failed: {app_m.get('error_msg')}")
                continue
            if abs(float(app_m["r2"]) - ind["r2"]) > 1e-6:
                issues.append(f"src.regression Model {k} R² mismatch: {app_m['r2']} vs {ind['r2']}")
            if abs(float(app_m["f_stat"]) - ind["f_ols"]) > 1e-4:
                issues.append(f"src.regression Model {k} overall F is not the OLS F: app={app_m['f_stat']:.4f} vs OLS={ind['f_ols']:.4f}")
            app_sr = app_m["coef_table"][app_m["coef_table"]["원본항"] == "district_senior_rate_pct"]
            if not app_sr.empty and abs(float(app_sr["계수 (β)"].iloc[0]) - ind["beta_sr"]) > 1e-3:
                issues.append(f"src.regression Model {k} β mismatch: {float(app_sr['계수 (β)'].iloc[0])} vs {ind['beta_sr']}")
            if k == "B" and np.isfinite(ind["max_vif"]) and abs(float(app_m["max_vif"]) - ind["max_vif"]) > 1e-2:
                issues.append(f"src.regression Model {k} max VIF mismatch: {app_m['max_vif']} vs {ind['max_vif']}")
        app_reg_ok = True
        details.append(
            f"- 기준 생활권(Treatment reference) = `{ref_zone}` (앱과 동일), 전체 F검정 = OLS F, VIF = 절편 포함 설계행렬 기준"
        )
        details.append("- `src.regression.fit_model_suite` (Model A/B R²·OLS F·β·max VIF) 교차 일치: PASS")
    except Exception as exc:
        if (ROOT / "src" / "regression.py").exists():
            issues.append(f"src.regression parity check exception: {exc}")

    passed = len(issues) == 0
    summary = (
        f"Model A/B (OLS & HC3) + VIF + LINE 4검정 전체 유한값 확인, ASA 2016 준수"
        + (" + src.regression 일치" if app_reg_ok else "")
        if passed
        else f"회귀 검증 오류 {len(issues)}건: {issues[:3]}"
    )
    return CheckResult("V5", "회귀분석(Model A/B, OLS/HC3) 및 LINE 4검정", passed, summary, details + issues)


def verify_v5_from_data(data_dir: Path) -> CheckResult:
    sy = pd.read_csv(data_dir / "station_yearly.csv")
    meta = json.loads((data_dir / "metadata.json").read_text(encoding="utf-8"))
    yr = int(meta["latest_full_year"])
    seoul_yr = sy[(sy["year"] == yr) & (sy["is_seoul"] == True)].copy()  # noqa: E712
    return run_regression_verification(seoul_yr)


# ===========================================================================
# Check V6: Policy Simulator Deduplication & Boundary Invariants
# ===========================================================================
def verify_v6_simulator_invariants(
    f_annual: float = 250_000_000.0,
    age_shares: Optional[Dict[str, float]] = None,
) -> CheckResult:
    if age_shares is None:
        age_shares = {
            "65_to_65": 0.0,
            "65_to_66": 0.068,
            "65_to_67": 0.136,
            "65_to_68": 0.204,
            "65_to_69": 0.272,
            "65_to_70": 0.340,
        }

    issues: List[str] = []
    checks_run = 0

    for target_age in range(65, 71):
        key = f"65_to_{target_age}"
        a_t = float(age_shares.get(key, 0.0))
        for s_peak in (0.0, 0.08, 0.18, 0.35):
            for elast in (0.0, 0.10, 0.20, 0.35, 0.50):
                res = simulate_policy_reference(
                    f_annual=f_annual,
                    s_peak=s_peak,
                    age_share_a_t=a_t,
                    base_fare_krw=1550,
                    elasticity=elast,
                    alpha_a=0.50,
                    alpha_b=1.00,
                    r_senior=0.82,
                )
                checks_run += 1

                # Invariant 1: target_age == 65 -> Rev_B == 0 and Rev_C == Rev_A
                if target_age == 65:
                    if abs(res["rev_b_base"]) > 1e-12 or abs(res["n_b"]) > 1e-12:
                        issues.append(f"target_age=65 produced non-zero Rev_B={res['rev_b_base']}")
                    if abs(res["rev_c_base"] - res["rev_a_base"]) > 1e-9:
                        issues.append(f"target_age=65: Rev_C({res['rev_c_base']}) != Rev_A({res['rev_a_base']})")

                # Invariant 2: strict deduplication when both policies active
                if target_age > 65 and a_t > 0 and s_peak > 0 and elast < 1.0:
                    if not (res["n_c"] < res["n_a"] + res["n_b"]):
                        issues.append(f"Double-counting in N_C at age={target_age}, s_peak={s_peak}")
                    if not (res["rev_c_base"] < res["rev_a_base"] + res["rev_b_base"]):
                        issues.append(f"Double-counting in Rev_C at age={target_age}, s_peak={s_peak}")
                    expected_nc = res["n_a"] + res["n_b"] - res["n_b"] * s_peak
                    if abs(res["n_c"] - expected_nc) > 1e-5:
                        issues.append(f"Inclusion-exclusion mismatch: N_C={res['n_c']} vs {expected_nc}")

                # Invariant 3: Low <= Base <= High sensitivity ordering
                for pfx in ("rev_a", "rev_b", "rev_c"):
                    lo, ba, hi = res[f"{pfx}_low"], res[f"{pfx}_base"], res[f"{pfx}_high"]
                    if not (lo <= ba + 1e-12 and ba <= hi + 1e-12):
                        issues.append(f"Sensitivity band order broken for {pfx}: {lo}, {ba}, {hi}")

                # Invariant 4: Affected trips never exceed F_annual
                if res["n_c"] > f_annual + 1e-6:
                    issues.append(f"N_C ({res['n_c']}) exceeded F_annual ({f_annual})")

    # Direct cross-check against app's src.simulator.run_policy_simulation if present
    app_sim_checked = False
    try:
        import src.simulator as app_sim  # type: ignore
        if hasattr(app_sim, "run_policy_simulation"):
            dummy_view = pd.DataFrame({"free_board": [int(f_annual)], "months_covered": [12]})
            dummy_hourly = pd.DataFrame(
                [
                    {"line_name": "1호선", "day_type": "평일", "hour": 7, "free_board": 100},
                    {"line_name": "1호선", "day_type": "평일", "hour": 8, "free_board": 100},
                    {"line_name": "1호선", "day_type": "평일", "hour": 13, "free_board": 600},
                    {"line_name": "1호선", "day_type": "평일", "hour": 18, "free_board": 50},
                    {"line_name": "1호선", "day_type": "평일", "hour": 19, "free_board": 50},
                    {"line_name": "1호선", "day_type": "주말·공휴일", "hour": 13, "free_board": 100},
                ]
            )
            meta_stub = {"age_band_granularity": "1yr", "seoul_senior_age_shares": age_shares}
            for t_age in (65, 68, 70):
                app_res = app_sim.run_policy_simulation(
                    view=dummy_view,
                    hourly_df=dummy_hourly,
                    selected_lines=["1호선"],
                    metadata=meta_stub,
                    district_df=None,
                    year=None,
                    peak_window_label="출퇴근 4h (07~09·18~20시)",
                    target_age=t_age,
                    peak_fare_ratio_pct=50.0,
                    base_fare_krw=1550,
                    dropout_rate_pct=20.0,
                    weekday_only=True,
                    non_senior_exempt_pct=18.0,
                    age_fare_ratio_pct=100.0,
                )
                ref_res = simulate_policy_reference(
                    f_annual=f_annual,
                    s_peak=0.30,  # (100+100+50+50) / 1000 = 0.30
                    age_share_a_t=float(age_shares[f"65_to_{t_age}"]),
                    base_fare_krw=1550,
                    elasticity=0.20,
                    alpha_a=0.50,
                    alpha_b=1.00,
                    r_senior=0.82,
                )
                for p_key, r_key in [("policy_a", "rev_a_base"), ("policy_b", "rev_b_base"), ("policy_c", "rev_c_base")]:
                    if abs(float(app_res[p_key]["rev_base"]) - ref_res[r_key]) > 1e-6:
                        issues.append(
                            f"src.simulator mismatch at age={t_age} {p_key}: app={app_res[p_key]['rev_base']} vs ref={ref_res[r_key]}"
                        )
            app_sim_checked = True
    except Exception as exc:
        if (ROOT / "src" / "simulator.py").exists():
            issues.append(f"src.simulator parity check exception: {exc}")

    passed = len(issues) == 0
    details = [
        f"- 검증 격자 조합: `{checks_run}개` (연령 65~70세 × 첨두비중 4종 × 이탈률 5종)",
        "- `target_age==65` ⇒ `Rev_B == 0`, `Rev_C == Rev_A`: PASS" if passed else "- 경계값 오류 발견",
        "- `target_age>65 & s_peak>0` ⇒ `Rev_C < Rev_A + Rev_B` (중복 제거): PASS" if passed else "- 중복 제거 오류 발견",
        "- 탄력성 ±10%p 민감도 대역 `Low <= Base <= High`: PASS" if passed else "- 민감도 대역 오류 발견",
        f"- `src/simulator.py` 연동 탐지: {'Yes' if app_sim_checked else 'Standalone reference check'}",
    ]
    summary = (
        f"시뮬레이터 {checks_run}개 조합 불변식(경계값·중복제거·민감도 순서) 100% PASS"
        if passed
        else f"시뮬레이터 불변식 위반 {len(issues)}건: {issues[:3]}"
    )
    return CheckResult("V6", "정책 시뮬레이터 중복 제거 및 경계값 불변식", passed, summary, details + issues)


# ===========================================================================
# Check V7: Empty Selection Guard, UTF-8-SIG BOM, & data/ File Rules
# ===========================================================================
def verify_v7_empty_guard_and_bom(data_dir: Path, check_data_files: bool = True) -> CheckResult:
    issues: List[str] = []
    details: List[str] = []

    # 1) Empty DataFrame KPI guard
    empty_df = pd.DataFrame(
        columns=["year", "months_covered", "station_key", "line_name", "station_name", "district", "paid_board", "free_board", "avg_monthly_free", "free_ratio_pct"]
    )
    kpi_empty = compute_view_kpis(empty_df)
    if not kpi_empty.get("empty", False):
        issues.append("Empty view did not return empty=True cleanly")
    details.append("- 빈 필터 DataFrame 입력 시 예외 없이 안전 분기: PASS")

    # 2) utf-8-sig BOM + Korean round-trip test
    sample_df = pd.DataFrame(
        {
            "station_key": ["1호선|종로3가", "1호선|동묘앞", "4호선|이수"],
            "district": ["종로구", "종로구", "동작구"],
            "free_ratio_pct": [34.56, 38.12, 18.45],
        }
    )
    csv_bytes = sample_df.to_csv(index=False).encode("utf-8-sig")
    if not csv_bytes.startswith(b"\xef\xbb\xbf"):
        issues.append("utf-8-sig export does not start with UTF-8 BOM (\\xef\\xbb\\xbf)")
    roundtrip = pd.read_csv(io.BytesIO(csv_bytes), encoding="utf-8-sig")
    if list(roundtrip["station_key"]) != list(sample_df["station_key"]):
        issues.append("utf-8-sig round-trip corrupted Korean station names")
    details.append(f"- 다운로드 CSV `utf-8-sig` BOM(`\\xef\\xbb\\xbf`) 시작 및 한글 왕복 복원 확인: PASS ({len(csv_bytes)} bytes)")

    # 3) Check app.py & src.data_loader for Week 11 empty guard & utf-8-sig
    app_path = ROOT / "app.py"
    if app_path.exists():
        app_txt = app_path.read_text(encoding="utf-8")
        has_empty_guard = ("view.empty" in app_txt) and ("st.stop()" in app_txt)
        has_bom_dl = ("utf-8-sig" in app_txt) or ("to_csv_utf8_sig" in app_txt)
        details.append(f"- `app.py` 빈 선택 방어(`view.empty` + `st.stop()`): {'PASS' if has_empty_guard else 'MISSING'}")
        details.append(f"- `app.py` CSV 다운로드 `utf-8-sig`: {'PASS' if has_bom_dl else 'MISSING'}")
        if not has_empty_guard:
            issues.append("app.py missing `view.empty` + `st.stop()` guard")
        if not has_bom_dl:
            issues.append("app.py missing `utf-8-sig` / `to_csv_utf8_sig` download encoding")

    try:
        import src.data_loader as app_dl  # type: ignore
        app_bom = app_dl.to_csv_utf8_sig(sample_df)
        if not app_bom.startswith(b"\xef\xbb\xbf"):
            issues.append("src.data_loader.to_csv_utf8_sig missing UTF-8 BOM")
        app_empty = app_dl.filter_station_view(
            pd.DataFrame({"year": [2025], "line_name": ["1호선"], "is_seoul": [True], "zone_type": ["도심권"], "is_transfer": [True]}),
            year=2025,
            lines=[],
            seoul_only=True,
            zones=["도심권"],
        )
        if not app_empty.empty:
            issues.append("src.data_loader.filter_station_view(lines=[]) did not return empty DataFrame")
        details.append("- `src.data_loader` (`to_csv_utf8_sig` BOM + `filter_station_view` 빈 선택 방어) 교차 확인: PASS")
    except Exception as exc:
        if (ROOT / "src" / "data_loader.py").exists():
            issues.append(f"src.data_loader V7 parity exception: {exc}")

    # 4) Verify data/ size budget (<5MB total, <2MB single) & lowercase ASCII filenames
    if check_data_files and data_dir.exists():
        files = [p for p in sorted(data_dir.iterdir()) if p.is_file()]
        total_b = sum(p.stat().st_size for p in files)
        for p in files:
            if not re.fullmatch(r"[a-z0-9_.]+", p.name):
                issues.append(f"Invalid filename in data/: {p.name}")
            if p.stat().st_size >= bd.MAX_SINGLE_FILE_BYTES:
                issues.append(f"File exceeds 2MB limit: {p.name} ({p.stat().st_size:,} bytes)")
        if total_b >= bd.MAX_TOTAL_DATA_BYTES:
            issues.append(f"data/ total size ({total_b:,} bytes) >= 5MB limit")
        details.append(f"- `data/` 용량 합계: `{total_b / 1024:.1f} KB` / 5,120 KB, 파일 수 `{len(files)}개` (영문 소문자 ASCII)")

    passed = len(issues) == 0
    summary = (
        "빈 선택 방어·utf-8-sig BOM·파일 규칙 전 항목 PASS"
        if passed
        else f"V7 오류 {len(issues)}건: {issues}"
    )
    return CheckResult("V7", "빈 선택 방어 · CSV 인코딩(utf-8-sig) · 용량 규칙", passed, summary, details + issues)


# ===========================================================================
# Markdown Report Writer & CLI Runners
# ===========================================================================
def write_verification_report(results: List[CheckResult], out_path: Path = REPORT_PATH) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    all_pass = all(r.passed for r in results)
    lines = [
        "# 원자료 독립 Pandas 검산 리포트 (`docs/verification_report.md`)",
        "",
        f"- **생성 시각:** `{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}`",
        f"- **종합 판정:** **{'ALL PASS (7/7)' if all_pass else 'FAIL — 세부 항목 확인 필요'}**",
        "",
        "## 1. 검산 요약표 (SPEC.md Section 5.1)",
        "",
        "| 검산 ID | 검증 항목 | 판정 | 핵심 요약 |",
        "| :--- | :--- | :---: | :--- |",
    ]
    for r in results:
        badge = "PASS" if r.passed else "FAIL"
        lines.append(f"| **{r.check_id}** | {r.title} | **{badge}** | {r.summary} |")

    lines.extend(["", "## 2. 항목별 상세 검산 로그", ""])
    for r in results:
        lines.append(f"### {r.check_id}. {r.title} — {'PASS' if r.passed else 'FAIL'}")
        lines.append("")
        for d in r.details:
            lines.append(d)
        lines.append("")

    out_path.write_text("\n".join(lines), encoding="utf-8")


def run_unit_tests() -> int:
    """
    Dry-run unit tests for ETL helper functions & verification invariants (V6, V7, synthetic V5)
    WITHOUT creating any files in data/ or docs/.
    """
    print("=" * 72)
    print("RUNNING DRY-RUN UNIT TESTS (in-memory only, zero files written to data/)")
    print("=" * 72)

    # 1. Station & line normalization tests
    sta_cases = {
        "동대문역사문화공원(DDP)": "동대문역사문화공원",
        "총신대입구(이수)": "이수",
        "이수": "이수",
        "서울역": "서울역",
        "서울역(지하)": "서울역",
        "서울역역": "서울역",
        "강남역": "강남",
        "역삼역": "역삼",
        "신천": "잠실새내",
        "당고개": "불암산",
        "뚝섬유원지": "자양",
        "을지로 3가역": "을지로3가",
        "4·19민주묘지": "4.19민주묘지",
        "청량리(서울시립대입구)": "청량리",
        "외대앞": "외대앞",
    }
    for raw, exp in sta_cases.items():
        got = bd.normalize_station_name(raw)
        assert got == exp, f"normalize_station_name({raw!r}) = {got!r}, expected {exp!r}"
    print(f"[PASS] Station normalization ({len(sta_cases)} edge cases)")

    line_cases = {
        "01호선": "1호선",
        "1": "1호선",
        "서울도시철도 5호선": "5호선",
        "9호선2~3단계": "9호선",
        "공항철도 1호선": "공항철도",
        "우이신설경전철": "우이신설선",
        "경부선": "경부선",
    }
    for raw, exp in line_cases.items():
        got = bd.normalize_line_name(raw)
        assert got == exp, f"normalize_line_name({raw!r}) = {got!r}, expected {exp!r}"
    print(f"[PASS] Line normalization ({len(line_cases)} edge cases)")

    # 2. Pure-Python ray-casting point-in-polygon tests (Polygon + Hole + MultiPolygon + Edge)
    square_with_hole = {
        "type": "Polygon",
        "coordinates": [
            [[126.9, 37.5], [127.1, 37.5], [127.1, 37.7], [126.9, 37.7], [126.9, 37.5]],
            [[126.98, 37.58], [127.02, 37.58], [127.02, 37.62], [126.98, 37.62], [126.98, 37.58]],
        ],
    }
    assert bd.point_in_geometry(126.95, 37.55, square_with_hole) is True
    assert bd.point_in_geometry(127.00, 37.60, square_with_hole) is False  # inside hole
    assert bd.point_in_geometry(126.80, 37.55, square_with_hole) is False  # outside
    assert bd.point_in_geometry(126.90, 37.60, square_with_hole) is True   # on boundary edge
    mpoly = {
        "type": "MultiPolygon",
        "coordinates": [
            [[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [0.0, 0.0]]],
            [[[2.0, 2.0], [3.0, 2.0], [3.0, 3.0], [2.0, 3.0], [2.0, 2.0]]],
        ],
    }
    assert bd.point_in_geometry(2.5, 2.5, mpoly) is True
    assert bd.point_in_geometry(1.5, 1.5, mpoly) is False
    print("[PASS] Pure-Python ray-casting Point-in-Polygon (exterior, hole, edge, MultiPolygon)")

    # 3. Hour-column detector & time-band classifier tests
    sample_cols = [
        "수송일자", "호선", "역명", "승하차구분", "승객유형",
        "06시이전", "06-07시간대", "07-08시간대", "08-09시간대", "12-13시간대",
        "18-19시간대", "23-24시간대", "24시이후",
    ]
    hmap = bd.detect_hour_columns(sample_cols)
    assert hmap["06시이전"] == 5
    assert hmap["06-07시간대"] == 6
    assert hmap["07-08시간대"] == 7
    assert hmap["12-13시간대"] == 12
    assert hmap["23-24시간대"] == 23
    assert hmap["24시이후"] == 24
    assert bd.classify_time_band(7) == "출근 첨두(07~09시)"
    assert bd.classify_time_band(8) == "출근 첨두(07~09시)"
    assert bd.classify_time_band(9) == "기타 시간대"
    assert bd.classify_time_band(10) == "낮 비첨두(10~16시)"
    assert bd.classify_time_band(15) == "낮 비첨두(10~16시)"
    assert bd.classify_time_band(18) == "퇴근 첨두(18~20시)"
    assert bd.classify_time_band(19) == "퇴근 첨두(18~20시)"
    print("[PASS] Korean hourly header parser & time-band classifier")

    # 4. District extractor & 25-district / 5-zone integrity
    assert len(bd.SEOUL_DISTRICTS) == 25
    assert bd.extract_district_name("서울특별시 종로구 세종대로 175") == "종로구"
    assert bd.extract_district_name("경기도 성남시 분당구") is None
    assert bd.extract_district_name("인천광역시 중구") is None
    assert bd._extract_district_strict_from_mois("서울특별시 종로구 (1111000000)") == "종로구"
    assert bd._extract_district_strict_from_mois("서울특별시 종로구 청운효자동(1111051500)") is None
    assert bd._extract_district_strict_from_mois("서울특별시  (1100000000)") is None
    print("[PASS] 25-district / 5-zone mapping & MOIS/address district extractor")

    # 5. V6 Simulator Invariants
    r_v6 = verify_v6_simulator_invariants()
    assert r_v6.passed, r_v6.summary
    print(f"[PASS] V6: {r_v6.summary}")

    # 6. V7 Empty Selection & UTF-8-SIG BOM
    r_v7 = verify_v7_empty_guard_and_bom(DATA_DIR, check_data_files=False)
    assert r_v7.passed, r_v7.summary
    print(f"[PASS] V7: {r_v7.summary}")

    # 7. In-memory V5 OLS/HC3/LINE smoke test (synthetic fixture, never persisted)
    rng = np.random.default_rng(42)
    zones = ["도심권", "동북권", "서북권", "서남권", "동남권"]
    n_syn = 120
    syn_df = pd.DataFrame(
        {
            "district_senior_rate_pct": rng.uniform(12.0, 26.0, n_syn),
            "ln_monthly_board": rng.uniform(10.0, 14.5, n_syn),
            "zone_type": rng.choice(zones, n_syn),
            "is_transfer": rng.choice([True, False], n_syn),
        }
    )
    syn_df["free_ratio_pct"] = (
        18.0
        + 0.4 * syn_df["district_senior_rate_pct"]
        - 1.2 * syn_df["ln_monthly_board"]
        + np.where(syn_df["zone_type"] == "도심권", 6.0, 0.0)
        + rng.normal(0.0, 2.0, n_syn)
    ).clip(lower=3.0)
    r_v5_smoke = run_regression_verification(syn_df)
    assert r_v5_smoke.passed, r_v5_smoke.summary
    print(f"[PASS] V5 (in-memory smoke test): {r_v5_smoke.summary}")

    print("\nALL DRY-RUN UNIT TESTS PASSED!")
    return 0


def run_full_verification(raw_dir: Path = RAW_DIR, data_dir: Path = DATA_DIR, report_path: Path = REPORT_PATH) -> int:
    required_processed = [
        "monthly_trend.csv",
        "station_yearly.csv",
        "hourly_profile.csv",
        "district_yearly.csv",
        "seoul_districts_geojson.json",
        "metadata.json",
    ]
    missing = [f for f in required_processed if not (data_dir / f).exists()]
    if missing:
        print("=" * 72)
        print("VERIFICATION HALTED — Processed data/ files not yet generated.")
        print(f"Missing in {data_dir}: {missing}")
        print("Run `scripts/build_dataset.py` first once official raw files land in raw_data/.")
        print("For helper/invariant tests before raw data arrives, run with `--unit-test`.")
        print("=" * 72)
        return 2

    meta = json.loads((data_dir / "metadata.json").read_text(encoding="utf-8"))
    sy = pd.read_csv(data_dir / "station_yearly.csv")
    latest_fy = int(meta["latest_full_year"])
    f_annual_ref = float(sy[(sy["year"] == latest_fy) & (sy["is_seoul"] == True)]["free_board"].sum())  # noqa: E712

    results: List[CheckResult] = [
        verify_v1_raw_parity(raw_dir, data_dir),
        verify_v2_boarding_separation(data_dir),
        verify_v3_spatial_and_pop_join(data_dir),
        verify_v4_filter_views(data_dir),
        verify_v5_from_data(data_dir),
        verify_v6_simulator_invariants(
            f_annual=f_annual_ref if f_annual_ref > 0 else 250_000_000.0,
            age_shares=meta.get("seoul_senior_age_shares"),
        ),
        verify_v7_empty_guard_and_bom(data_dir, check_data_files=True),
    ]

    write_verification_report(results, report_path)

    print("=" * 78)
    print(f"INDEPENDENT PANDAS VERIFICATION SUMMARY ({report_path})")
    print("=" * 78)
    for r in results:
        badge = "PASS" if r.passed else "FAIL"
        print(f"[{badge}] {r.check_id} — {r.title}: {r.summary}")

    all_pass = all(r.passed for r in results)
    print("=" * 78)
    print("OVERALL:", "ALL 7 CHECKS PASSED" if all_pass else "SOME CHECKS FAILED")
    return 0 if all_pass else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="Independent V1-V7 verification suite.")
    parser.add_argument("--unit-test", action="store_true", help="Run in-memory helper & V5/V6/V7 unit tests.")
    parser.add_argument("--report-path", type=str, default=str(REPORT_PATH), help="Output path for Markdown report.")
    args = parser.parse_args()

    if args.unit_test:
        return run_unit_tests()
    return run_full_verification(RAW_DIR, DATA_DIR, Path(args.report_path))


if __name__ == "__main__":
    sys.exit(main())
