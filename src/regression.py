"""Clean Weeks 6-7 OLS regression module: Model A & Model B, VIF, LINE 4-tests, HC3, in-sample 95% CI."""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.diagnostic import het_breuschpagan, linear_reset
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.stattools import durbin_watson


def format_p_value(p: float) -> str:
    """Format p-value strictly per ASA 2016 / Week 6 rule (never print 0.000)."""
    if p is None or not np.isfinite(p):
        return "N/A"
    if p < 0.001:
        return "p < 0.001"
    return f"p = {p:.3f}"


def format_p_short(p: float) -> str:
    """Compact table p-value format (`< 0.001` or `0.XXX`)."""
    if p is None or not np.isfinite(p):
        return "N/A"
    if p < 0.001:
        return "< 0.001"
    return f"{p:.3f}"


def _humanize_term(term: str, ref_zone: str | None = None) -> str:
    """Translate patsy/statsmodels parameter names into plain Korean labels."""
    if term == "Intercept":
        return "절편 (상수항)"
    if term == "district_senior_rate_pct":
        return "자치구 65세+ 고령비율 (%p)"
    if term == "ln_monthly_board":
        return "역 이용규모 ln(월평균 승차)"
    if "C(is_transfer)" in term:
        return "환승역 여부 (환승=1)"

    zone_match = re.search(r"C\(zone_type.*?\)\[T\.([^\]]+)\]", term)
    if zone_match:
        z_name = zone_match.group(1)
        ref_txt = f" (기준: {ref_zone})" if ref_zone else ""
        return f"생활권: {z_name}{ref_txt}"
    return term


def prepare_regression_df(view: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Filter `view` to valid Seoul 25-district station observations for OLS (retains all real outliers)."""
    n_total = int(len(view))
    seoul_df = view[view["is_seoul"]].copy()
    req_cols = ["free_ratio_pct", "district_senior_rate_pct", "ln_monthly_board"]
    df_reg = seoul_df.dropna(subset=req_cols).copy()
    df_reg = df_reg[df_reg["free_ratio_pct"] > 0].copy().reset_index(drop=True)

    meta = {
        "n_total_view": n_total,
        "n_reg": int(len(df_reg)),
        "n_districts": int(df_reg["district"].nunique(dropna=True)) if not df_reg.empty else 0,
    }
    return df_reg, meta


def _pick_reference_zone(df_reg: pd.DataFrame) -> str | None:
    zones = sorted(df_reg["zone_type"].dropna().unique().tolist())
    if len(zones) < 2:
        return None
    if "동남권" in zones:
        return "동남권"
    return zones[0]


def _build_formulas(df_reg: pd.DataFrame) -> tuple[dict[str, tuple[str, str]], str | None, list[str]]:
    """Build Model A (simple) and Model B (multiple + controls) adapting cleanly to filtered levels."""
    ref_zone = _pick_reference_zone(df_reg)
    has_transfer_var = df_reg["is_transfer"].nunique(dropna=True) >= 2
    dropped: list[str] = []

    rhs_b = ["district_senior_rate_pct", "ln_monthly_board"]
    if ref_zone is not None:
        rhs_b.append(f"C(zone_type, Treatment(reference='{ref_zone}'))")
    else:
        dropped.append("생활권 더미(단일 권역)")

    if has_transfer_var:
        rhs_b.append("C(is_transfer)")
    else:
        dropped.append("환승역 더미(단일 유형)")

    formulas: dict[str, tuple[str, str]] = {
        "A": ("단순회귀 (고령비율만)", "free_ratio_pct ~ district_senior_rate_pct"),
        "B": ("다중회귀 (+이용규모·생활권·환승)", f"free_ratio_pct ~ {' + '.join(rhs_b)}"),
    }
    return formulas, ref_zone, dropped


def _compute_vif_map(raw_fit: Any, is_simple: bool) -> dict[str, float | None]:
    """Compute VIF for each design-matrix column (excluding Intercept)."""
    names = list(raw_fit.model.exog_names)
    exog = np.asarray(raw_fit.model.exog, dtype=float)
    vif_map: dict[str, float | None] = {}
    if is_simple or exog.shape[1] <= 2:
        for nm in names:
            vif_map[nm] = None if nm == "Intercept" else 1.0
        return vif_map

    for idx, nm in enumerate(names):
        if nm == "Intercept":
            vif_map[nm] = None
            continue
        try:
            val = float(variance_inflation_factor(exog, idx))
            vif_map[nm] = val if np.isfinite(val) else None
        except Exception:
            vif_map[nm] = None
    return vif_map


def _run_line_tests(raw_fit: Any) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run Week 7 LINE 4 diagnostic tests (RESET, DW, Shapiro-Wilk, Breusch-Pagan)."""
    resid = np.asarray(raw_fit.resid, dtype=float)
    exog = np.asarray(raw_fit.model.exog, dtype=float)

    # L: Ramsey RESET
    reset_f, reset_p = float("nan"), float("nan")
    try:
        res_reset = linear_reset(raw_fit, power=3, use_f=True)
        reset_f = float(np.asarray(res_reset.fvalue).item())
        reset_p = float(np.asarray(res_reset.pvalue).item())
    except Exception:
        try:
            res_reset = linear_reset(raw_fit, power=2, use_f=True)
            reset_f = float(np.asarray(res_reset.fvalue).item())
            reset_p = float(np.asarray(res_reset.pvalue).item())
        except Exception:
            pass

    # I: Durbin-Watson (cross-sectional reference value)
    dw_stat = float(durbin_watson(resid)) if len(resid) > 2 else float("nan")

    # N: Shapiro-Wilk
    sw_w, sw_p = float("nan"), float("nan")
    try:
        sample_resid = resid[:5000] if len(resid) > 5000 else resid
        sw_res = stats.shapiro(sample_resid)
        sw_w, sw_p = float(sw_res.statistic), float(sw_res.pvalue)
    except Exception:
        pass

    # E: Breusch-Pagan
    bp_lm, bp_p = float("nan"), float("nan")
    try:
        bp_res = het_breuschpagan(resid, exog)
        bp_lm, bp_p = float(bp_res[0]), float(bp_res[1])
    except Exception:
        pass

    rows = [
        {
            "가정 (LINE)": "L · 선형성",
            "검정": "Ramsey RESET",
            "통계량": f"F = {reset_f:.2f}" if np.isfinite(reset_f) else "N/A",
            "p-value": format_p_short(reset_p),
            "판정 (p<0.05 경고)": (
                "⚠ 경고 (비선형·거점역 영향)"
                if np.isfinite(reset_p) and reset_p < 0.05
                else ("양호" if np.isfinite(reset_p) else "계산 불가")
            ),
        },
        {
            "가정 (LINE)": "I · 독립성",
            "검정": "Durbin-Watson",
            "통계량": f"DW = {dw_stat:.2f}" if np.isfinite(dw_stat) else "N/A",
            "p-value": "— (횡단면)",
            "판정 (p<0.05 경고)": "참고치 (역별 횡단면 자료)",
        },
        {
            "가정 (LINE)": "N · 정규성",
            "검정": "Shapiro-Wilk",
            "통계량": f"W = {sw_w:.3f}" if np.isfinite(sw_w) else "N/A",
            "p-value": format_p_short(sw_p),
            "판정 (p<0.05 경고)": (
                "⚠ 경고 (거점역 우측 꼬리 · 대표본 참고)"
                if np.isfinite(sw_p) and sw_p < 0.05
                else ("양호" if np.isfinite(sw_p) else "계산 불가")
            ),
        },
        {
            "가정 (LINE)": "E · 등분산성",
            "검정": "Breusch-Pagan",
            "통계량": f"LM = {bp_lm:.2f}" if np.isfinite(bp_lm) else "N/A",
            "p-value": format_p_short(bp_p),
            "판정 (p<0.05 경고)": (
                "⚠ 경고 (HC3 적용 권장)"
                if np.isfinite(bp_p) and bp_p < 0.05
                else ("양호 (HC3로 재확인)" if np.isfinite(bp_p) else "계산 불가")
            ),
        },
    ]

    diag_dict = {
        "reset_f": reset_f,
        "reset_p": reset_p,
        "dw": dw_stat,
        "shapiro_w": sw_w,
        "shapiro_p": sw_p,
        "bp_lm": bp_lm,
        "bp_p": bp_p,
    }
    return pd.DataFrame(rows), diag_dict


def _fit_single_model(
    key: str,
    name: str,
    formula: str,
    df_reg: pd.DataFrame,
    cov_type: str,
    ref_zone: str | None,
    dropped_terms: list[str],
) -> dict[str, Any]:
    """Fit one OLS model (classical OLS + optional HC3 SE) and package diagnostics."""
    try:
        if len(df_reg) < 8:
            raise ValueError(f"유효 서울 역 표본 부족(n={len(df_reg)}). 8개 이상 역을 선택해 주세요.")
        if df_reg["district_senior_rate_pct"].nunique(dropna=True) < 2:
            raise ValueError("자치구 고령비율 분산 부족(단일 자치구)으로 회귀분석이 불가합니다.")

        ols_model = smf.ols(formula=formula, data=df_reg)
        raw_fit = ols_model.fit()
        if raw_fit.df_resid <= 2:
            raise ValueError(f"자유도 부족(df_resid={int(raw_fit.df_resid)}).")

        active_fit = ols_model.fit(cov_type="HC3") if cov_type == "HC3" else raw_fit

        is_simple = key == "A"
        vif_map = _compute_vif_map(raw_fit, is_simple=is_simple)
        ci_df = active_fit.conf_int(alpha=0.05)

        coef_rows = []
        for term in active_fit.params.index:
            beta = float(active_fit.params[term])
            se = float(active_fit.bse[term])
            tval = float(active_fit.tvalues[term])
            pval = float(active_fit.pvalues[term])
            ci_lo = float(ci_df.loc[term, 0])
            ci_hi = float(ci_df.loc[term, 1])
            vif_val = vif_map.get(term)
            coef_rows.append(
                {
                    "원본항": term,
                    "변수": _humanize_term(term, ref_zone=ref_zone),
                    "계수 (β)": round(beta, 4),
                    "표준오차 (SE)": round(se, 4),
                    "95% CI": f"[{ci_lo:.2f}, {ci_hi:.2f}]",
                    "95% CI 하한": round(ci_lo, 4),
                    "95% CI 상한": round(ci_hi, 4),
                    "t값": round(tval, 2),
                    "p-value": format_p_short(pval),
                    "VIF": round(vif_val, 2) if vif_val is not None else np.nan,
                    "_p_raw": pval,
                }
            )
        coef_table = pd.DataFrame(coef_rows)
        line_df, line_dict = _run_line_tests(raw_fit)

        fitted_vals = np.asarray(raw_fit.fittedvalues, dtype=float)
        resid_vals = np.asarray(raw_fit.resid, dtype=float)
        r_std = float(np.std(resid_vals, ddof=1)) if len(resid_vals) > 1 else 1.0
        std_resid = resid_vals / (r_std if r_std > 0 else 1.0)

        fitted_df = df_reg.copy()
        fitted_df["predicted_pct"] = fitted_vals
        fitted_df["residual_pct"] = resid_vals
        fitted_df["std_resid"] = std_resid

        # Classical OLS overall F-test (Week 6-7 standard)
        f_val = float(np.asarray(raw_fit.fvalue).item())
        f_pval = float(np.asarray(raw_fit.f_pvalue).item())

        valid_vifs = [v for v in vif_map.values() if v is not None and np.isfinite(v)]
        max_vif = max(valid_vifs) if valid_vifs else 1.0

        return {
            "ok": True,
            "error_msg": "",
            "key": key,
            "name": name,
            "formula": formula,
            "cov_type": cov_type,
            "ref_zone": ref_zone,
            "dropped_terms": dropped_terms,
            "nobs": int(active_fit.nobs),
            "df_model": int(raw_fit.df_model),
            "df_resid": int(raw_fit.df_resid),
            "r2": float(raw_fit.rsquared),
            "adj_r2": float(raw_fit.rsquared_adj),
            "f_stat": f_val,
            "f_pvalue": f_pval,
            "f_pvalue_str": format_p_value(f_pval),
            "max_vif": max_vif,
            "raw_fit": raw_fit,
            "active_fit": active_fit,
            "coef_table": coef_table,
            "line_table": line_df,
            "line_stats": line_dict,
            "fitted_df": fitted_df,
        }
    except Exception as exc:
        return {
            "ok": False,
            "error_msg": str(exc),
            "key": key,
            "name": name,
            "formula": formula,
            "cov_type": cov_type,
            "ref_zone": ref_zone,
            "dropped_terms": dropped_terms,
        }


def fit_model_suite(df_reg: pd.DataFrame, cov_type: str = "HC3") -> dict[str, Any]:
    """Fit Model A (simple) and Model B (multiple controls) and build a crisp 2-row comparison table."""
    formulas, ref_zone, dropped = _build_formulas(df_reg)
    models: dict[str, dict[str, Any]] = {}
    for key, (name, formula) in formulas.items():
        models[key] = _fit_single_model(
            key=key,
            name=name,
            formula=formula,
            df_reg=df_reg,
            cov_type=cov_type,
            ref_zone=ref_zone,
            dropped_terms=dropped if key == "B" else [],
        )

    ma, mb = models["A"], models["B"]
    comp_rows = []
    for key in ("A", "B"):
        m = models[key]
        if not m["ok"]:
            comp_rows.append(
                {
                    "모형": m["name"],
                    "설명력 (R²)": "—",
                    "전체 F검정": "—",
                    "최대 VIF": "—",
                }
            )
            continue
        r2_str = f"{m['r2'] * 100:.1f}%"
        if key == "B" and ma["ok"] and ma["r2"] > 0:
            mult = m["r2"] / ma["r2"]
            if mult >= 1.5:
                r2_str = f"{m['r2'] * 100:.1f}% ({mult:.0f}배↑)"
        vif_str = "— (단순)" if key == "A" else (
            f"{m['max_vif']:.2f} (양호)" if m["max_vif"] < 5.0 else f"{m['max_vif']:.2f} (주의)"
        )
        comp_rows.append(
            {
                "모형": m["name"],
                "설명력 (R²)": r2_str,
                "전체 F검정": f"F = {m['f_stat']:.2f} ({m['f_pvalue_str']})",
                "최대 VIF": vif_str,
            }
        )

    return {
        "models": models,
        "comparison_table": pd.DataFrame(comp_rows),
        "ref_zone": ref_zone,
        "dropped_terms": dropped,
    }


def predict_in_sample_curve(
    model_res: dict[str, Any],
    df_reg: pd.DataFrame,
    x_col: str = "district_senior_rate_pct",
    n_points: int = 80,
) -> pd.DataFrame:
    """Compute strictly in-sample [min(X), max(X)] prediction + 95% CI ribbon (no extrapolation)."""
    if not model_res.get("ok") or df_reg.empty or x_col not in df_reg.columns:
        return pd.DataFrame()

    x_min = float(df_reg[x_col].min())
    x_max = float(df_reg[x_col].max())
    if not (np.isfinite(x_min) and np.isfinite(x_max)) or x_max <= x_min:
        return pd.DataFrame()

    grid_x = np.linspace(x_min, x_max, n_points)
    grid_df = pd.DataFrame({x_col: grid_x})

    if x_col != "district_senior_rate_pct":
        grid_df["district_senior_rate_pct"] = float(df_reg["district_senior_rate_pct"].median())
    if x_col != "ln_monthly_board" and "ln_monthly_board" in df_reg.columns:
        grid_df["ln_monthly_board"] = float(df_reg["ln_monthly_board"].median())

    ref_zone = model_res.get("ref_zone") or str(df_reg["zone_type"].mode().iloc[0])
    grid_df["zone_type"] = ref_zone
    if "is_transfer" in df_reg.columns:
        grid_df["is_transfer"] = bool(df_reg["is_transfer"].mode().iloc[0])

    act_pred = model_res["active_fit"].get_prediction(grid_df).summary_frame(alpha=0.05)
    mean_hat = act_pred["mean"].to_numpy(dtype=float)
    mean_se = act_pred["mean_se"].to_numpy(dtype=float)
    df_resid = max(1, int(model_res["raw_fit"].df_resid))
    t_crit = float(stats.t.ppf(0.975, df=df_resid))

    return pd.DataFrame(
        {
            "x": grid_x,
            "mean": mean_hat,
            "ci_low": np.clip(mean_hat - t_crit * mean_se, 0.0, None),
            "ci_high": mean_hat + t_crit * mean_se,
        }
    )
