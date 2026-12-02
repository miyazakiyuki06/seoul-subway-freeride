"""Deduplicated Policy Simulator (Peak Charging A vs. Age Threshold B vs. Mixed C)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

# 3 clean user-facing peak-charging options
PEAK_WINDOWS: dict[str, list[int]] = {
    "출근 2h (07~09시)": [7, 8],
    "출퇴근 4h (07~09·18~20시)": [7, 8, 18, 19],
    "출퇴근 6h (07~10·17~20시)": [7, 8, 9, 17, 18, 19],
}

# Transparent fixed simulation constants (disclosed directly below sliders & in formula expander)
DEFAULT_BASE_FARE_KRW: int = 1550
DEFAULT_DROPOUT_RATE_PCT: float = 20.0
DEFAULT_NON_SENIOR_EXEMPT_PCT: float = 18.0
DEFAULT_AGE_FARE_RATIO_PCT: float = 100.0
DEFAULT_PEAK_WINDOW_LABEL: str = "출퇴근 4h (07~09·18~20시)"


def compute_peak_share(
    hourly_df: pd.DataFrame,
    lines: list[str],
    peak_hours: list[int],
    weekday_only: bool = True,
) -> tuple[float, dict[str, Any]]:
    """Compute observed share s_peak of annual free-ride trips falling in target peak window."""
    if hourly_df is None or hourly_df.empty:
        return 0.0, {"covered_lines": [], "fallback_used": True, "note": "시간대 데이터 없음"}

    avail_lines = set(hourly_df["line_name"].unique())
    matched = [ln for ln in lines if ln in avail_lines]
    fallback_used = False
    if matched:
        sub = hourly_df[hourly_df["line_name"].isin(matched)].copy()
        used_lines = matched
    else:
        sub = hourly_df.copy()
        used_lines = sorted(avail_lines)
        fallback_used = True

    total_free = float(sub["free_board"].sum())
    if total_free <= 0:
        return 0.0, {"covered_lines": used_lines, "fallback_used": fallback_used, "note": "무임 승차량 0"}

    day_types = set(sub["day_type"].unique())
    has_weekday_split = ("평일" in day_types) and (len(day_types) >= 2)

    if weekday_only:
        if has_weekday_split:
            num = float(sub[(sub["day_type"] == "평일") & (sub["hour"].isin(peak_hours))]["free_board"].sum())
            s_peak = num / total_free
            day_note = "실측 평일 기준"
        else:
            num = float(sub[sub["hour"].isin(peak_hours)]["free_board"].sum())
            s_peak = (num / total_free) * (5.0 / 7.0)
            day_note = "평일 환산(5/7)"
    else:
        num = float(sub[sub["hour"].isin(peak_hours)]["free_board"].sum())
        s_peak = num / total_free
        day_note = "전일(평일+주말) 기준"

    s_peak = float(np.clip(s_peak, 0.0, 1.0))
    return s_peak, {
        "covered_lines": used_lines,
        "fallback_used": fallback_used,
        "has_weekday_split": has_weekday_split,
        "note": day_note,
    }


def compute_age_reduction_share(
    target_age: int,
    metadata: dict[str, Any] | None = None,
    district_df: pd.DataFrame | None = None,
    year: int | None = None,
) -> tuple[float, str]:
    """Compute share a(T) of Seoul 65+ population in [65, target_age - 1]."""
    target_age = int(target_age)
    if target_age <= 65:
        return 0.0, "현행 65세 유지 (연령 상향 없음)"

    # Priority 1: Direct 1-year age columns in district_yearly.csv
    if district_df is not None and not district_df.empty:
        sub_d = district_df.copy()
        if year is not None and (sub_d["year"] == int(year)).any():
            sub_d = sub_d[sub_d["year"] == int(year)]
        else:
            latest_y = int(sub_d["year"].max())
            sub_d = sub_d[sub_d["year"] == latest_y]

        needed_1yr = [f"pop_{a}" for a in range(65, min(target_age, 70))]
        if (
            "senior_65_plus" in sub_d.columns
            and needed_1yr
            and all(c in sub_d.columns for c in needed_1yr)
            and sub_d[needed_1yr].notna().all().all()
        ):
            denom = float(sub_d["senior_65_plus"].sum())
            if denom > 0:
                num = float(sub_d[needed_1yr].sum().sum())
                share = float(np.clip(num / denom, 0.0, 1.0))
                return share, f"서울 25개 구 1세별 실측 (65~{target_age - 1}세 / 65세+)"

        # Priority 2: 5-year 65-69 band in district_yearly.csv
        if (
            "senior_65_69" in sub_d.columns
            and "senior_65_plus" in sub_d.columns
            and sub_d["senior_65_69"].notna().any()
        ):
            denom = float(sub_d["senior_65_plus"].sum())
            num_65_69 = float(sub_d["senior_65_69"].sum())
            if denom > 0 and num_65_69 > 0:
                share_65_69 = num_65_69 / denom
                span = min(target_age - 65, 5)
                share = float(np.clip(share_65_69 * (span / 5.0), 0.0, 1.0))
                return share, f"서울 65~69세 비중({share_65_69*100:.1f}%) 적용"

    # Priority 3: metadata.json seoul_senior_age_shares
    if metadata and isinstance(metadata.get("seoul_senior_age_shares"), dict):
        shares = metadata["seoul_senior_age_shares"]
        key = f"65_to_{target_age}"
        val = shares.get(key)
        if val is not None:
            fval = float(val)
            if fval > 1.0:
                fval /= 100.0
            fval = float(np.clip(fval, 0.0, 1.0))
            return fval, f"서울 1세별 메타 실측 (65~{target_age - 1}세)"

    return 0.0, "연령대 인구 비중 정보 없음 (0% 적용)"


def run_policy_simulation(
    view: pd.DataFrame,
    hourly_df: pd.DataFrame,
    selected_lines: list[str],
    metadata: dict[str, Any] | None,
    district_df: pd.DataFrame | None,
    year: int | None,
    peak_window_label: str = DEFAULT_PEAK_WINDOW_LABEL,
    target_age: int = 68,
    peak_fare_ratio_pct: float = 50.0,
    base_fare_krw: int = DEFAULT_BASE_FARE_KRW,
    dropout_rate_pct: float = DEFAULT_DROPOUT_RATE_PCT,
    weekday_only: bool = True,
    non_senior_exempt_pct: float = DEFAULT_NON_SENIOR_EXEMPT_PCT,
    age_fare_ratio_pct: float = DEFAULT_AGE_FARE_RATIO_PCT,
) -> dict[str, Any]:
    """Run exact non-overlapping Policy A, B, C simulation with +-10%p elasticity band."""
    months_covered = max(1, int(view["months_covered"].max())) if not view.empty else 12
    f_annual = float(view["free_board"].sum()) * (12.0 / months_covered) if not view.empty else 0.0
    total_fare_equiv_eok = f_annual * float(base_fare_krw) / 1e8

    peak_hours = PEAK_WINDOWS.get(peak_window_label, [7, 8, 18, 19])
    s_peak, peak_meta = compute_peak_share(
        hourly_df=hourly_df,
        lines=selected_lines,
        peak_hours=peak_hours,
        weekday_only=weekday_only,
    )
    a_age, age_note = compute_age_reduction_share(
        target_age=target_age,
        metadata=metadata,
        district_df=district_df,
        year=year,
    )

    e = float(np.clip(dropout_rate_pct / 100.0, 0.0, 1.0))
    ret_base = float(np.clip(1.0 - e, 0.0, 1.0))
    ret_low = float(np.clip(1.0 - (e + 0.10), 0.0, 1.0))   # conservative (+10%p dropout)
    ret_high = float(np.clip(1.0 - (e - 0.10), 0.0, 1.0))  # optimistic (-10%p dropout)

    alpha_a = float(np.clip(peak_fare_ratio_pct / 100.0, 0.0, 1.0))
    alpha_b = float(np.clip(age_fare_ratio_pct / 100.0, 0.0, 1.0))
    r_senior = float(np.clip(1.0 - non_senior_exempt_pct / 100.0, 0.0, 1.0))
    p_fare = float(base_fare_krw)

    # Deduplicated policy formulas (zero double-counting in Policy C)
    n_a = f_annual * s_peak
    n_b = f_annual * r_senior * a_age
    overlap_trips = n_b * s_peak
    n_c_remaining_peak = max(0.0, f_annual - n_b) * s_peak
    n_c = n_b + n_c_remaining_peak

    def _calc_revs(ret: float) -> tuple[float, float, float, float]:
        rev_a = n_a * ret * (alpha_a * p_fare) / 1e8
        rev_b = n_b * ret * (alpha_b * p_fare) / 1e8
        rev_c = rev_b + (n_c_remaining_peak * ret * (alpha_a * p_fare) / 1e8)
        overlap_rev = overlap_trips * ret * (alpha_a * p_fare) / 1e8
        return rev_a, rev_b, rev_c, overlap_rev

    rev_a_base, rev_b_base, rev_c_base, overlap_rev_base = _calc_revs(ret_base)
    rev_a_low, rev_b_low, rev_c_low, _ = _calc_revs(ret_low)
    rev_a_high, rev_b_high, rev_c_high, _ = _calc_revs(ret_high)

    aff_a_pct = (n_a / f_annual * 100.0) if f_annual > 0 else 0.0
    aff_b_pct = (n_b / f_annual * 100.0) if f_annual > 0 else 0.0
    aff_c_pct = (n_c / f_annual * 100.0) if f_annual > 0 else 0.0
    overlap_pct = (overlap_trips / f_annual * 100.0) if f_annual > 0 else 0.0

    def _recovery_pct(rev_eok: float) -> float:
        return (rev_eok / total_fare_equiv_eok * 100.0) if total_fare_equiv_eok > 0 else 0.0

    return {
        "f_annual": f_annual,
        "months_covered": months_covered,
        "total_fare_equiv_eok": total_fare_equiv_eok,
        "s_peak": s_peak,
        "a_age": a_age,
        "r_senior": r_senior,
        "peak_meta": peak_meta,
        "age_note": age_note,
        "params": {
            "base_fare_krw": base_fare_krw,
            "dropout_rate_pct": dropout_rate_pct,
            "peak_window_label": peak_window_label,
            "weekday_only": weekday_only,
            "peak_fare_ratio_pct": peak_fare_ratio_pct,
            "target_age": target_age,
            "non_senior_exempt_pct": non_senior_exempt_pct,
            "age_fare_ratio_pct": age_fare_ratio_pct,
        },
        "policy_a": {
            "trips": n_a,
            "affected_pct": aff_a_pct,
            "rev_low": rev_a_low,
            "rev_base": rev_a_base,
            "rev_high": rev_a_high,
            "recovery_pct": _recovery_pct(rev_a_base),
        },
        "policy_b": {
            "trips": n_b,
            "affected_pct": aff_b_pct,
            "rev_low": rev_b_low,
            "rev_base": rev_b_base,
            "rev_high": rev_b_high,
            "recovery_pct": _recovery_pct(rev_b_base),
        },
        "policy_c": {
            "trips": n_c,
            "affected_pct": aff_c_pct,
            "rev_low": rev_c_low,
            "rev_base": rev_c_base,
            "rev_high": rev_c_high,
            "recovery_pct": _recovery_pct(rev_c_base),
            "overlap_trips": overlap_trips,
            "overlap_pct": overlap_pct,
            "overlap_rev_removed_eok": overlap_rev_base,
        },
    }
