"""서울 지하철 무임승차 실증 분석 및 정책 시뮬레이터 (3-Tab · 6-Chart Streamlined Dashboard)."""

from __future__ import annotations

import html
from typing import Any

import pandas as pd
import streamlit as st

from src.charts import (
    fig_hourly_reversal,
    fig_line_boxplot,
    fig_line_diagnostics,
    fig_policy_revenue_bar,
    fig_regression_scatter,
    fig_seoul_map,
    fig_trend_and_donut,
)
from src.data_loader import (
    DATA_DIR,
    SEOUL_CORE_LINES,
    SEOUL_ZONES,
    check_data_ready,
    compute_iqr_stats,
    compute_kpis,
    filter_hourly_view,
    filter_monthly_view,
    filter_station_view,
    load_all_data,
    to_csv_utf8_sig,
)
from src.regression import (
    fit_model_suite,
    format_p_value,
    predict_in_sample_curve,
    prepare_regression_df,
)
from src.simulator import (
    DEFAULT_AGE_FARE_RATIO_PCT,
    DEFAULT_BASE_FARE_KRW,
    DEFAULT_DROPOUT_RATE_PCT,
    DEFAULT_NON_SENIOR_EXEMPT_PCT,
    PEAK_WINDOWS,
    run_policy_simulation,
)
from src.theme import (
    FREE_AMBER,
    NAVY,
    PAID_TEAL,
    RESID_POS,
    SLATE_MUTED,
    inject_editorial_css,
    render_insight_banner,
    render_kpi_card,
    render_masthead,
    render_warning_banner,
)

# Hide Plotly modebar on every chart (hover tooltips & legend clicks stay active)
PLOTLY_CONFIG: dict[str, Any] = {"displayModeBar": False}


# ---------------------------------------------------------------------------
# Page Configuration & Light Editorial Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="서울 지하철 무임승차 분석 및 정책 시뮬레이터",
    page_icon="🚇",
    layout="wide",
    initial_sidebar_state="expanded",
)
inject_editorial_css()


def _summarize_hourly_metrics(hdf: pd.DataFrame) -> dict[str, float]:
    """Compute time-band shares & free ratios from an aggregated hourly DataFrame."""
    if hdf.empty:
        return {}
    am_df = hdf[hdf["hour"].isin([7, 8])]
    mid_df = hdf[hdf["hour"].between(10, 15)]
    pm_df = hdf[hdf["hour"].isin([18, 19])]
    tot_free = float(hdf["free_board"].sum())
    am_tot = float(am_df["total_board"].sum())
    mid_tot = float(mid_df["total_board"].sum())
    pm_tot = float(pm_df["total_board"].sum())
    am_r = float(am_df["free_board"].sum()) / am_tot * 100.0 if am_tot > 0 else 0.0
    mid_r = float(mid_df["free_board"].sum()) / mid_tot * 100.0 if mid_tot > 0 else 0.0
    pm_r = float(pm_df["free_board"].sum()) / pm_tot * 100.0 if pm_tot > 0 else 0.0
    return {
        "free_mid_share": float(mid_df["free_board"].sum()) / tot_free * 100.0 if tot_free > 0 else 0.0,
        "am_free_ratio": am_r,
        "mid_free_ratio": mid_r,
        "pm_free_ratio": pm_r,
        "mid_to_am_mult": (mid_r / am_r) if am_r > 0 else 0.0,
    }


# ---------------------------------------------------------------------------
# Data Readiness Check & Cached Load
# ---------------------------------------------------------------------------
data_ready, missing_list = check_data_ready(DATA_DIR)
if not data_ready:
    render_masthead(year_label="데이터 준비 대기", station_count=0, total_seoul_stations=258)
    render_warning_banner(
        "전처리 데이터(`data/`)가 아직 생성되지 않았습니다",
        f"누락 파일: {', '.join(missing_list)} — `python scripts/build_dataset.py` 실행 후 새로고침해 주세요.",
    )
    st.stop()

bundle = load_all_data(DATA_DIR)
monthly_df: pd.DataFrame = bundle["monthly"]
station_df: pd.DataFrame = bundle["station"]
hourly_df: pd.DataFrame = bundle["hourly"]
district_df: pd.DataFrame = bundle["district"]
geojson_data: dict[str, Any] = bundle["geojson"]
metadata: dict[str, Any] = bundle["metadata"]

base_fare_krw = int(metadata.get("default_base_fare_krw", DEFAULT_BASE_FARE_KRW))

# Fixed clean analysis scope: Seoul 25 districts, Lines 1~8 valid stations (is_seoul == True)
seoul_core_df = station_df[
    station_df["is_seoul"] & station_df["line_name"].isin(SEOUL_CORE_LINES)
].copy()
available_years_raw = sorted(seoul_core_df["year"].dropna().unique().astype(int).tolist())
year_months_map = seoul_core_df.groupby("year")["months_covered"].max().to_dict()
default_year = int(metadata.get("latest_full_year", 2025))
# Order: 2025 (default full year), 2024, 2026 (partial)
ordered_years = [y for y in [default_year, 2024, 2026] if y in available_years_raw]
for y in sorted(available_years_raw, reverse=True):
    if y not in ordered_years:
        ordered_years.append(y)

core_lines = [ln for ln in SEOUL_CORE_LINES if ln in set(seoul_core_df["line_name"].unique())]

if "sb_lines" not in st.session_state:
    st.session_state["sb_lines"] = core_lines.copy()
if "sb_zones" not in st.session_state:
    st.session_state["sb_zones"] = SEOUL_ZONES.copy()


def _set_lines(lines_to_set: list[str]) -> None:
    st.session_state["sb_lines"] = lines_to_set.copy()


# ---------------------------------------------------------------------------
# Sidebar: ONLY 3 Widgets + Compact Summary + CSV Download
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 🚇 분석 조건")
    st.caption("서울시 25개 자치구 · 1~8호선 유효역 기준")

    # Widget 1: Year selector
    selected_year: int = st.selectbox(
        "① 기준 연도",
        options=ordered_years,
        index=0,
        format_func=lambda y: (
            f"{y}년 (연간)"
            if int(year_months_map.get(y, 12)) >= 12
            else f"{y}년 (1~{int(year_months_map.get(y, 6))}월)"
        ),
        key="sb_year",
    )

    # Widget 2: Lines 1~8 multiselect + 4 quick presets
    selected_lines: list[str] = st.multiselect(
        "② 노선 선택 (1~8호선)",
        options=core_lines,
        key="sb_lines",
        placeholder="노선을 1개 이상 선택하세요",
    )
    p_r1_c1, p_r1_c2 = st.columns(2)
    with p_r1_c1:
        st.button("전체", on_click=_set_lines, args=(core_lines,), use_container_width=True)
    with p_r1_c2:
        st.button("1호선", on_click=_set_lines, args=(["1호선"],), use_container_width=True)
    p_r2_c1, p_r2_c2 = st.columns(2)
    with p_r2_c1:
        st.button("2호선", on_click=_set_lines, args=(["2호선"],), use_container_width=True)
    with p_r2_c2:
        st.button("1·2호선", on_click=_set_lines, args=(["1호선", "2호선"],), use_container_width=True)

    # Widget 3: 5 Seoul Zones multiselect
    selected_zones: list[str] = st.multiselect(
        "③ 5대 생활권",
        options=SEOUL_ZONES,
        key="sb_zones",
        placeholder="생활권을 1개 이상 선택하세요",
    )


# Canonical `view` (fixed to Seoul 25 districts, Lines 1~8)
total_seoul_year = int((seoul_core_df["year"] == selected_year).sum())
view = filter_station_view(
    station_df=station_df,
    year=selected_year,
    lines=selected_lines,
    seoul_only=True,
    zones=selected_zones,
    transfer_mode="전체",
)

months_cov_year = int(year_months_map.get(selected_year, 12))
year_badge_text = (
    f"{selected_year}년 (연간)" if months_cov_year >= 12 else f"{selected_year}년 (1~{months_cov_year}월)"
)

# Mandatory Empty-Selection Guard (Week 11)
if view.empty:
    with st.sidebar:
        st.markdown("---")
        st.markdown(
            f'<div class="sidebar-summary">선택 역 수: <strong>0 / {total_seoul_year:,}개</strong></div>',
            unsafe_allow_html=True,
        )
    render_masthead(
        year_label=year_badge_text,
        station_count=0,
        total_seoul_stations=total_seoul_year,
    )
    st.warning("선택한 조건에 해당하는 역이 없습니다. 사이드바에서 노선이나 생활권을 하나 이상 선택해 주세요.")
    st.stop()


# Compute KPIs & shared filtered views
prev_year = selected_year - 1
prev_view = (
    filter_station_view(
        station_df=station_df,
        year=prev_year,
        lines=selected_lines,
        seoul_only=True,
        zones=selected_zones,
        transfer_mode="전체",
    )
    if prev_year in available_years_raw
    else station_df.iloc[0:0].copy()
)
kpis = compute_kpis(view=view, prev_view=prev_view, base_fare_krw=base_fare_krw)
months_cov = kpis["months_covered"]

# Active lines present in current filtered `view` (keeps hourly & monthly views synchronized with zone filter too)
active_lines = [ln for ln in core_lines if ln in set(view["line_name"].unique())]
monthly_view = filter_monthly_view(monthly_df, lines=active_lines, seoul_only=True)
hourly_weekday_view, _ = filter_hourly_view(hourly_df, lines=active_lines, day_type="평일")
weekday_h_stats = _summarize_hourly_metrics(hourly_weekday_view)

# Sidebar compact summary + CSV download
with st.sidebar:
    st.markdown("---")
    st.markdown(
        f"""
        <div class="sidebar-summary">
            <div>선택 역 수: <strong>{kpis['station_count']:,} / {total_seoul_year:,}개</strong></div>
            <div>무임 비중: <strong>{kpis['free_ratio_pct']:.1f}%</strong> · 중앙값 <strong>{kpis['median_ratio']:.1f}%</strong></div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.download_button(
        label="📥 현재 필터 데이터 CSV 다운로드",
        data=to_csv_utf8_sig(view),
        file_name=f"seoul_subway_freeride_{selected_year}.csv",
        mime="text/csv",
        use_container_width=True,
    )


# ---------------------------------------------------------------------------
# Top Masthead + Conditional 2026 Partial-Year Banner + 3 Clean KPIs
# ---------------------------------------------------------------------------
render_masthead(
    year_label=year_badge_text,
    station_count=kpis["station_count"],
    total_seoul_stations=total_seoul_year,
)

if months_cov < 12:
    render_warning_banner(
        f"{selected_year}년 부분 집계 안내",
        f"{selected_year}년은 1~{months_cov}월({months_cov}개월) 자료만 포함합니다. 연간 추정 운임과 시뮬레이션은 12개월 연환산(×{12 // months_cov}) 기준으로 표시합니다.",
    )

# 3 Clean KPI Cards
top1_row = view.loc[view["free_ratio_pct"].idxmax()]
bot1_row = view.loc[view["free_ratio_pct"].idxmin()]
fare_display_eok = kpis["annualized_fare_eok"] if months_cov < 12 else kpis["est_fare_eok"]
fare_prefix = "연환산" if months_cov < 12 else "추정"

k_c1, k_c2, k_c3 = st.columns(3)
with k_c1:
    render_kpi_card(
        label="무임 승차 비중",
        value=f"{kpis['free_ratio_pct']:.1f}%",
        accent_color=FREE_AMBER,
        subtext=f"월평균 {kpis['avg_monthly_free']/1e4:,.0f}만 명 · {fare_prefix} {fare_display_eok:,.0f}억/년",
    )
with k_c2:
    if weekday_h_stats:
        kpi2_val = f"{weekday_h_stats['am_free_ratio']:.1f}% → {weekday_h_stats['mid_free_ratio']:.1f}%"
        kpi2_sub = f"낮 시간대가 {weekday_h_stats['mid_to_am_mult']:.1f}배 높음 (평일 기준)"
    else:
        kpi2_val = "—"
        kpi2_sub = "시간대 집계 대상 없음"
    render_kpi_card(
        label="출근 vs 낮 무임비율",
        value=kpi2_val,
        accent_color=PAID_TEAL,
        subtext=kpi2_sub,
    )
with k_c3:
    render_kpi_card(
        label="역별 무임비율 중앙값",
        value=f"{kpis['median_ratio']:.1f}%",
        accent_color=NAVY,
        subtext=(
            f"최고 {top1_row['station_name']} {top1_row['free_ratio_pct']:.1f}% · "
            f"최저 {bot1_row['station_name']} {bot1_row['free_ratio_pct']:.1f}%"
        ),
    )

st.markdown("<div style='height:0.45rem;'></div>", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# 3 Clean Editorial Tabs (6 Main Charts Total)
# ---------------------------------------------------------------------------
tab1, tab2, tab3 = st.tabs(
    [
        "① 언제 몰릴까? (시간대 반전)",
        "② 어디에 몰릴까? (분포 · 지도 · 회귀)",
        "③ 어떻게 풀까? (정책 시뮬레이터 · 결론)",
    ]
)


# ===========================================================================
# TAB 1: Temporal Reversal (2 Main Charts: Chart 1 & Chart 2)
# ===========================================================================
with tab1:
    t1_banner_slot = st.container()

    t1_day_type = st.radio(
        "시간대 요일 기준",
        options=["평일", "주말·공휴일"],
        index=0,
        horizontal=True,
        key="t1_day_type",
    )
    hourly_view_t1, _ = filter_hourly_view(hourly_df, lines=active_lines, day_type=t1_day_type)
    h_t1 = _summarize_hourly_metrics(hourly_view_t1)

    if h_t1:
        mid_share = h_t1["free_mid_share"]
        if t1_day_type == "평일":
            share_phrase = f"절반({mid_share:.1f}%)" if 45.0 <= mid_share <= 52.0 else f"{mid_share:.1f}%"
            t1_headline = f"무임승차는 출퇴근 혼잡의 주범이 아닙니다 — {share_phrase}이 낮 10~16시에 몰립니다."
        else:
            t1_headline = f"주말·공휴일에도 무임승차의 {mid_share:.1f}%가 낮 10~16시에 집중됩니다."
    else:
        t1_headline = f"선택 구간({year_badge_text})의 무임 승차 비중은 {kpis['free_ratio_pct']:.1f}%입니다."

    with t1_banner_slot:
        render_insight_banner(tag="핵심 발견 ① · 시간대 반전", headline=t1_headline)

    # Chart 1: Full-width Hero 2-panel subplot
    st.plotly_chart(
        fig_hourly_reversal(hourly_view_t1, day_type_label=t1_day_type),
        use_container_width=True,
        config=PLOTLY_CONFIG,
    )

    # Chart 2: Cohesive 1x2 subplot (Monthly Trend 64% + Paid/Free Donut 36%)
    st.plotly_chart(
        fig_trend_and_donut(
            monthly_view=monthly_view,
            total_paid=kpis["total_paid"],
            total_free=kpis["total_free"],
            selected_year=selected_year,
            year_label=year_badge_text,
        ),
        use_container_width=True,
        config=PLOTLY_CONFIG,
    )

    # Collapsed official data lineage & transparent exclusion criteria
    with st.expander("📚 데이터 출처 및 집계 기준 보기"):
        source_table = pd.DataFrame(
            [
                {
                    "기관": "서울교통공사",
                    "데이터셋 ID": "15099330 · 15101985",
                    "내용": "1~8호선 역별 일별·시간대별 승객유형별 승하차 (15101985 노인 합계 100% 교차검증 일치)",
                    "기간·규모": "2024.01~2026.06 (396만 행)",
                },
                {
                    "기관": "국가철도공단·국토교통부",
                    "데이터셋 ID": "15013205 (+15044231·15081868)",
                    "내용": "전국도시철도역사정보표준데이터 (역 좌표·주소·자치구 277/277 매칭)",
                    "기간·규모": "2026.06 기준",
                },
                {
                    "기관": "통계청 (KOSTAT)",
                    "데이터셋 ID": "서울 25개 자치구 경계 GeoJSON",
                    "내용": "자치구 공간결합(Point-in-Polygon) 및 단계구분도 배경",
                    "기간·규모": "25개 자치구",
                },
                {
                    "기관": "행정안전부",
                    "데이터셋 ID": "15097972 (주민등록 1세별 인구)",
                    "내용": "서울시 25개 자치구 65세+ 고령비율 및 65~69세 1세별 비중",
                    "기간·규모": "2024~2026년",
                },
            ]
        )
        st.dataframe(source_table, use_container_width=True, hide_index=True)

        match_sum = metadata.get("station_match_summary", {})
        zero_gate = match_sum.get("zero_gate_excluded_stations", [])
        zero_gate_txt = ", ".join(s.replace("|", " ") for s in zero_gate) if zero_gate else "3호선 충무로, 6호선 신내·연신내, 7호선 까치울"
        staff_cnt = int(metadata.get("hourly_staff_excluded_board", 22_221_147))
        tot_all_board = int(monthly_df["total_board"].sum())
        staff_pct = staff_cnt / (tot_all_board + staff_cnt) * 100.0 if tot_all_board > 0 else 0.54
        st.markdown(
            f"""
            - **승차 기준 통일:** `무임비율 = 무임승차 / (유임승차 + 무임승차) × 100`. 하차 인원을 합산하면 1회 통행이 2배 과대계상되므로 승차만 집계합니다.
            - **직원 통행 제외:** 서울교통공사 직원 통행 `{staff_cnt:,}건` (전체 승차의 약 `{staff_pct:.2f}%`)은 유·무임 분석에서 제외했습니다.
            - **분석 범위 고정 (서울 25개 구 · 258개 유효역):** 1~8호선 전체 `277개 역` 중 자치구 고령인구 분모가 없는 **서울 외 수도권 16개 역**(미사·하남·광명·성남 등)과 **공동개찰구 승차 0건 4개 역**({zero_gate_txt})을 제외했습니다(`7호선 까치울`은 양쪽 중복, 총 19개 역 제외 → 서울 유효 258개 역).
            - **우대권 정의:** 서울교통공사 `우대권`은 65세 이상 경로·장애인·국가유공자 합산 기준입니다.
            """
        )


# ===========================================================================
# TAB 2: Distribution · Map · Regression (3 Main Charts: Charts 3, 4, 5)
# ===========================================================================
with tab2:
    # Read optional HC3 checkbox state (lives inside collapsed expander below; defaults to True)
    use_hc3 = bool(st.session_state.get("t2_use_hc3", True))
    cov_key = "HC3" if use_hc3 else "nonrobust"

    iqr_stats = compute_iqr_stats(view["free_ratio_pct"])
    outliers_df = (
        view[view["free_ratio_pct"] > iqr_stats["upper_fence"]]
        .sort_values("free_ratio_pct", ascending=False)
        .copy()
    )
    top3_df = view.nlargest(3, "free_ratio_pct")
    bot3_df = view.nsmallest(3, "free_ratio_pct")
    top3_names = "·".join(top3_df["station_name"].tolist())

    render_insight_banner(
        tag="핵심 발견 ② · 분포 · 지도 · 회귀",
        headline=f"어르신이 많이 사는 동네 ≠ 무임이 몰리는 역 — 시장·의료 거점역({top3_names})에 쏠립니다.",
    )

    # ---- Row 1 (65:35): Chart 3 (Boxplot) + Right Summary Card (NO extra chart) ----
    r1_left, r1_right = st.columns([0.65, 0.35])
    with r1_left:
        st.plotly_chart(fig_line_boxplot(view), use_container_width=True, config=PLOTLY_CONFIG)
    with r1_right:
        out_cnt = len(outliers_df)
        out_reason = (
            f"상한선(Q3+1.5×IQR = {iqr_stats['upper_fence']:.1f}%)을 넘는 {out_cnt}개 역은 데이터 오류가 아니라 "
            "전통시장·병원 거점역의 실제 수요 집중이므로 삭제하지 않고 보존합니다."
            if out_cnt > 0
            else f"현재 필터 구간에는 상한선({iqr_stats['upper_fence']:.1f}%) 초과 이상치 역이 없으며, 전체 중앙값은 {iqr_stats['median']:.1f}%입니다."
        )
        hi_items_html = "".join(
            f'<div class="rank-item high"><span>{i}. {html.escape(str(r["station_name"]))} '
            f'<small style="opacity:0.75;">({html.escape(str(r["line_name"]))})</small></span>'
            f'<strong>{r["free_ratio_pct"]:.1f}%</strong></div>'
            for i, (_, r) in enumerate(top3_df.iterrows(), start=1)
        )
        lo_items_html = "".join(
            f'<div class="rank-item low"><span>{i}. {html.escape(str(r["station_name"]))} '
            f'<small style="opacity:0.75;">({html.escape(str(r["line_name"]))})</small></span>'
            f'<strong>{r["free_ratio_pct"]:.1f}%</strong></div>'
            for i, (_, r) in enumerate(bot3_df.iterrows(), start=1)
        )
        st.markdown(
            f"""
            <div class="editorial-card" style="border-top:3px solid {RESID_POS};">
                <div class="editorial-card-badge" style="color:{RESID_POS};">9주차 이상치 보존 원칙</div>
                <div class="editorial-card-title">이상치 {out_cnt}역, 왜 지우지 않나요?</div>
                <div class="editorial-card-body">{html.escape(out_reason)}</div>
                <hr style="border:none;border-top:1px solid #E2E8F0;margin:0.65rem 0 0.5rem 0;" />
                <div class="rank-section">
                    <div class="rank-col-title" style="color:{RESID_POS};">▲ 무임비율 상위 3역 (거점역)</div>
                    {hi_items_html}
                </div>
                <div class="rank-section">
                    <div class="rank-col-title" style="color:{PAID_TEAL};">▼ 무임비율 하위 3역 (대조군)</div>
                    {lo_items_html}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # ---- Prepare Regression (Model A & Model B) ----
    df_reg, reg_meta = prepare_regression_df(view)
    can_regress = len(df_reg) >= 8 and df_reg["district_senior_rate_pct"].nunique(dropna=True) >= 2
    suite = fit_model_suite(df_reg, cov_type=cov_key) if can_regress else None
    model_a = suite["models"]["A"] if suite else {"ok": False}
    model_b = suite["models"]["B"] if suite else {"ok": False}

    dist_year_df = (
        district_df[district_df["year"] == selected_year].copy()
        if (not district_df.empty and (district_df["year"] == selected_year).any())
        else district_df[district_df["year"] == district_df["year"].max()].copy()
    )

    st.markdown("<div style='height:0.35rem;'></div>", unsafe_allow_html=True)

    # ---- Row 2 (50:50): Chart 4 (Seoul Map) + Chart 5 (Regression Scatter & Clean Summary) ----
    r2_left, r2_right = st.columns(2)

    with r2_left:
        map_mode = st.radio(
            "지도 표시 기준",
            options=["예측 대비 초과 무임(잔차)", "역별 실제 무임비율"],
            index=0,
            horizontal=True,
            key="t2_map_mode",
        )
        map_source = model_b["fitted_df"] if model_b.get("ok") else view
        st.plotly_chart(
            fig_seoul_map(
                map_df=map_source,
                district_year_df=dist_year_df,
                geojson_data=geojson_data,
                map_mode=map_mode,
            ),
            use_container_width=True,
            config=PLOTLY_CONFIG,
        )
        if model_b.get("ok"):
            pos3 = model_b["fitted_df"].nlargest(3, "residual_pct")
            pos3_txt = " · ".join(f"{r['station_name']}({r['residual_pct']:+.1f}%p)" for _, r in pos3.iterrows())
            neg3 = model_b["fitted_df"].nsmallest(3, "residual_pct")
            neg3_txt = " · ".join(f"{r['station_name']}({r['residual_pct']:+.1f}%p)" for _, r in neg3.iterrows())
            st.markdown(
                f"""
                <div class="reg-note-box">
                    <strong>🗺 지도 읽는 법 (다중회귀 잔차 기준)</strong>
                    <ul>
                        <li><strong style="color:{RESID_POS};">주황(+잔차 · 예측 초과 Top-3):</strong> {html.escape(pos3_txt)} — 고령인구 대비 외부 유입이 집중되는 시장·의료 거점역</li>
                        <li><strong style="color:{PAID_TEAL};">청록(-잔차 · 예측 미달 Top-3):</strong> {html.escape(neg3_txt)} — 주변 연령대 대비 통근·청년 비중이 높은 대조군</li>
                    </ul>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with r2_right:
        if not can_regress or not model_a.get("ok"):
            st.warning(
                "현재 필터에서는 서울 25개 자치구 유효 표본이 부족(8개 미만 또는 단일 자치구)하여 회귀분석을 표시할 수 없습니다. 노선이나 생활권을 넓혀 주세요."
            )
        else:
            # Align vertical height cleanly with map radio on left
            st.markdown(
                f"<div style='padding:0.42rem 0 0.56rem 0;font-size:0.86rem;font-weight:700;color:{NAVY};'>"
                f"📐 회귀 검증 (n = {model_b['nobs']}개 역 · {'HC3 강건 SE' if use_hc3 else '일반 OLS SE'})</div>",
                unsafe_allow_html=True,
            )
            curve_a = predict_in_sample_curve(model_a, df_reg, x_col="district_senior_rate_pct")
            r2_b_pct = model_b["r2"] * 100.0 if model_b.get("ok") else None
            st.plotly_chart(
                fig_regression_scatter(model_a=model_a, curve_df=curve_a, r2_multi_pct=r2_b_pct),
                use_container_width=True,
                config=PLOTLY_CONFIG,
            )

            # Super-clean full-width 2-row HTML comparison table directly below Chart 5 (zero truncation)
            r2_a_str = f"{model_a['r2'] * 100:.1f}%"
            f_a_str = f"F = {model_a['f_stat']:.2f}, {model_a['f_pvalue_str']}"
            if model_b.get("ok"):
                mult_b = (model_b["r2"] / model_a["r2"]) if model_a["r2"] > 0 else 0.0
                r2_b_str = (
                    f"<strong>{model_b['r2'] * 100:.1f}% ({mult_b:.0f}배↑)</strong>"
                    if mult_b >= 1.5
                    else f"<strong>{model_b['r2'] * 100:.1f}%</strong>"
                )
                f_b_str = (
                    f"F = {model_b['f_stat']:.2f}, {html.escape(model_b['f_pvalue_str'])} · "
                    f"<strong>VIF {model_b['max_vif']:.2f}</strong>"
                )
            else:
                r2_b_str = "—"
                f_b_str = "표본 부족"

            st.markdown(
                f"""
                <table class="reg-comp-table">
                    <thead>
                        <tr>
                            <th>모형</th>
                            <th>설명력 (R²)</th>
                            <th>검정 · 공선성</th>
                        </tr>
                    </thead>
                    <tbody>
                        <tr>
                            <td>단순회귀 (고령비율만)</td>
                            <td>{r2_a_str}</td>
                            <td>{html.escape(f_a_str)}</td>
                        </tr>
                        <tr>
                            <td><strong>다중회귀 (+이용규모·생활권·환승)</strong></td>
                            <td style="color:{NAVY};">{r2_b_str}</td>
                            <td>{f_b_str}</td>
                        </tr>
                    </tbody>
                </table>
                """,
                unsafe_allow_html=True,
            )

            # 3-bullet plain-Korean interpretation (dynamic from Model B)
            if model_b.get("ok"):
                ct = model_b["coef_table"]
                sr_row = ct[ct["원본항"] == "district_senior_rate_pct"]
                ln_row = ct[ct["원본항"] == "ln_monthly_board"]
                tr_row = ct[ct["원본항"].str.contains("is_transfer", na=False)]

                b1 = ""
                if not sr_row.empty:
                    r0 = sr_row.iloc[0]
                    b1 = (
                        f"<li><strong>고령비율 +1%p당 무임비율 {r0['계수 (β)']:+.2f}%p</strong> "
                        f"(95% CI [{r0['95% CI 하한']:.2f}, {r0['95% CI 상한']:.2f}], {format_p_value(float(r0['_p_raw']))})</li>"
                    )
                b2 = ""
                if not ln_row.empty:
                    r1 = ln_row.iloc[0]
                    b2 = (
                        f"<li><strong>이용객이 많은 대형역일수록 무임비율 하락</strong> "
                        f"(승차량 로그 계수 {r1['계수 (β)']:+.2f}%p, {format_p_value(float(r1['_p_raw']))})</li>"
                    )
                b3 = ""
                if not tr_row.empty:
                    r2 = tr_row.iloc[0]
                    p_tr = float(r2["_p_raw"])
                    tr_verdict = (
                        f"{format_p_value(p_tr)}로 0과 구별되지 않음"
                        if p_tr >= 0.05
                        else f"{r2['계수 (β)']:+.2f}%p ({format_p_value(p_tr)})"
                    )
                    b3 = f"<li><strong>환승 여부는 {tr_verdict}</strong> (단순 환승보다 역세권 성격이 핵심)</li>"

                st.markdown(
                    f"""
                    <div class="reg-note-box">
                        <strong>핵심 해석 (다중회귀 기준 · 관찰 데이터이므로 인과 단정 금지 → 연관성)</strong>
                        <ul>
                            {b1}
                            {b2}
                            {b3}
                        </ul>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    # ---- Collapsed Week 7 LINE Diagnostics & HC3 Expander ----
    with st.expander("🔍 상세 회귀 진단 보기 (수업 7주차 LINE · HC3)"):
        st.checkbox(
            "HC3 강건 표준오차 보기 (이분산성 보정 · 기본 적용)",
            value=True,
            key="t2_use_hc3",
            help="체크 해제 시 일반 OLS 표준오차와 비교할 수 있습니다.",
        )
        if not can_regress or not model_b.get("ok"):
            st.info("표본 부족으로 상세 진단을 표시할 수 없습니다.")
        else:
            # Diagnostic 1x2 Chart (Residual vs Fitted + Q-Q)
            st.plotly_chart(
                fig_line_diagnostics(model_b),
                use_container_width=True,
                config=PLOTLY_CONFIG,
            )

            # LINE 4-test summary table
            st.markdown("**① LINE 4대 가정 검정 요약 (가정 검정 p < 0.05는 위반 경고 신호)**")
            st.dataframe(model_b["line_table"], use_container_width=True, hide_index=True)

            # Compact Model B coefficient table (F -> t -> VIF order)
            st.markdown(
                f"**② 다중회귀(Model B) 계수 검정표** — "
                f"전체 F({model_b['df_model']}, {model_b['df_resid']}) = {model_b['f_stat']:.2f} ({model_b['f_pvalue_str']}) · "
                f"최대 VIF = {model_b['max_vif']:.2f}"
            )
            coef_disp = model_b["coef_table"][["변수", "계수 (β)", "95% CI", "t값", "p-value", "VIF"]].copy()
            coef_disp["계수 (β)"] = coef_disp["계수 (β)"].round(2)
            st.dataframe(coef_disp, use_container_width=True, hide_index=True)

            # Positive / Negative Residual Top-5 compact table
            res_df = model_b["fitted_df"]
            cols_r = ["station_name", "line_name", "district", "free_ratio_pct", "predicted_pct", "residual_pct"]
            ren_r = {
                "station_name": "역명",
                "line_name": "노선",
                "district": "자치구",
                "free_ratio_pct": "실제%",
                "predicted_pct": "예측%",
                "residual_pct": "잔차%p",
            }
            ex_c1, ex_c2 = st.columns(2)
            with ex_c1:
                st.markdown("**🔺 예측 초과 잔차 상위 5역**")
                p5 = res_df.nlargest(5, "residual_pct")[cols_r].rename(columns=ren_r)
                for col in ("실제%", "예측%", "잔차%p"):
                    p5[col] = p5[col].round(1)
                st.dataframe(p5, use_container_width=True, hide_index=True)
            with ex_c2:
                st.markdown("**🔻 예측 미달 잔차 상위 5역**")
                n5 = res_df.nsmallest(5, "residual_pct")[cols_r].rename(columns=ren_r)
                for col in ("실제%", "예측%", "잔차%p"):
                    n5[col] = n5[col].round(1)
                st.dataframe(n5, use_container_width=True, hide_index=True)


# ===========================================================================
# TAB 3: Policy Simulator & Conclusion (1 Main Chart: Chart 6)
# ===========================================================================
with tab3:
    t3_banner_slot = st.container()

    # 3 Intuitive Controls ONLY (clean 3-col control bar)
    peak_options = list(PEAK_WINDOWS.keys())
    s_c1, s_c2, s_c3 = st.columns(3)
    with s_c1:
        sim_peak_window = st.selectbox(
            "① 출퇴근 유료화 구간",
            options=peak_options,
            index=1,  # default: 출퇴근 4h (07~09·18~20시)
            key="sim_peak_window",
        )
    with s_c2:
        sim_target_age = st.slider(
            "② 무임 시작 연령 (세)",
            min_value=65,
            max_value=70,
            value=68,
            step=1,
            key="sim_target_age",
        )
    with s_c3:
        sim_peak_ratio = st.slider(
            "③ 출퇴근 부과 요금 비율 (%)",
            min_value=50,
            max_value=100,
            value=50,
            step=10,
            key="sim_peak_ratio",
        )

    st.caption(
        f"고정 전제: 현행 기본운임 {base_fare_krw:,}원(승차 기준) · 유료화 시 이탈률 {DEFAULT_DROPOUT_RATE_PCT:.0f}% · "
        f"비노인 우대(장애인·유공자) {DEFAULT_NON_SENIOR_EXEMPT_PCT:.0f}% 제외 · 평일 적용"
    )

    sim_res = run_policy_simulation(
        view=view,
        hourly_df=hourly_df,
        selected_lines=active_lines,
        metadata=metadata,
        district_df=district_df,
        year=selected_year,
        peak_window_label=sim_peak_window,
        target_age=int(sim_target_age),
        peak_fare_ratio_pct=float(sim_peak_ratio),
        base_fare_krw=base_fare_krw,
        dropout_rate_pct=DEFAULT_DROPOUT_RATE_PCT,
        weekday_only=True,
        non_senior_exempt_pct=DEFAULT_NON_SENIOR_EXEMPT_PCT,
        age_fare_ratio_pct=DEFAULT_AGE_FARE_RATIO_PCT,
    )
    pa, pb, pc = sim_res["policy_a"], sim_res["policy_b"], sim_res["policy_c"]

    # Top 1-line plain-Korean insight banner (rendered at very top via container slot)
    if sim_target_age > 65:
        t3_headline = (
            f"출퇴근 시간만 유료화해선 연 {pa['rev_base']:,.0f}억 원({pa['recovery_pct']:.1f}%)에 그칩니다 — "
            "연령 상향과 혼합해야 현실적입니다."
        )
    else:
        t3_headline = (
            f"현행 65세 유지 시 출퇴근 유료화만으로는 연 {pa['rev_base']:,.0f}억 원({pa['recovery_pct']:.1f}%)에 그칩니다 — "
            "연령 상향 슬라이더를 높여 혼합 효과를 비교해 보세요."
        )
    with t3_banner_slot:
        render_insight_banner(tag="핵심 발견 ③ · 정책 시뮬레이터", headline=t3_headline)

    # 3 Clean Result Metric Cards
    m_c1, m_c2, m_c3 = st.columns(3)
    with m_c1:
        render_kpi_card(
            label="대안 A · 출퇴근 유료화",
            value=f"{pa['rev_base']:,.1f}억 원/년",
            accent_color=PAID_TEAL,
            subtext=f"보전률 {pa['recovery_pct']:.1f}% · 영향 {pa['affected_pct']:.1f}%",
        )
    with m_c2:
        render_kpi_card(
            label=f"대안 B · 연령 상향 ({sim_target_age}세)",
            value=f"{pb['rev_base']:,.1f}억 원/년",
            accent_color=FREE_AMBER,
            subtext=f"보전률 {pb['recovery_pct']:.1f}% · 영향 {pb['affected_pct']:.1f}%",
        )
    with m_c3:
        render_kpi_card(
            label="대안 C · 혼합안 (중복 제외)",
            value=f"{pc['rev_base']:,.1f}억 원/년",
            accent_color=NAVY,
            subtext=f"보전률 {pc['recovery_pct']:.1f}% · 영향 {pc['affected_pct']:.1f}%",
        )

    st.markdown("<div style='height:0.35rem;'></div>", unsafe_allow_html=True)

    # Chart 6: Full-width clean 3-bar comparison (NO error bars, NO frontier scatter)
    st.plotly_chart(
        fig_policy_revenue_bar(sim_res),
        use_container_width=True,
        config=PLOTLY_CONFIG,
    )

    # Collapsed formula & deduplication assumptions expander
    with st.expander("📐 시뮬레이션 가정 및 계산식 보기"):
        st.latex(
            r"N_A = F_{\text{연간}} \cdot s_{\text{첨두}}, \quad "
            r"N_B = F_{\text{연간}} \cdot r_{\text{노인}} \cdot a(T), \quad "
            r"N_C = N_B + (F_{\text{연간}} - N_B) \cdot s_{\text{첨두}}"
        )
        st.latex(
            r"\text{Rev}_C = \text{Rev}_B + \frac{(F_{\text{연간}} - N_B) \cdot s_{\text{첨두}} \cdot (1 - e) \cdot (\alpha_A \cdot P_{\text{운임}})}{10^8}"
        )
        st.markdown(
            f"""
            - **연간 무임 승차 ($F_{{\\text{{연간}}}}$):** `{sim_res['f_annual']/1e4:,.1f}만 회/년` (연간 무임 운임환산액 `{sim_res['total_fare_equiv_eok']:,.1f}억 원`)
            - **출퇴근 무임 비중 ($s_{{\\text{{첨두}}}}$):** `{sim_res['s_peak']*100:.2f}%` ({sim_peak_window} · 평일 실측)
            - **연령 상향 대상 비중 ($r_{{\\text{{노인}}}} \\times a({sim_target_age})$):** `82% × {sim_res['a_age']*100:.2f}% = {pb['affected_pct']:.2f}%` ({sim_res['age_note']})
            - **중복 제거 효과:** 대안 A와 B가 겹치는 `{pc['overlap_trips']/1e4:,.1f}만 회/년` (**`{pc['overlap_rev_removed_eok']:,.1f}억 원`**)을 차감해 이중계산을 방지했습니다 (`{pa['rev_base']:,.1f} + {pb['rev_base']:,.1f} - {pc['overlap_rev_removed_eok']:,.1f} = {pc['rev_base']:,.1f}억 원`).
            - **이탈률 민감도 참고:** 이탈률 `10%~30%`(±10%p) 가정 시 대안 C 범위는 `{pc['rev_low']:,.1f} ~ {pc['rev_high']:,.1f}억 원/년`입니다.
            """
        )

    st.markdown("<div style='height:0.35rem;'></div>", unsafe_allow_html=True)

    # Bottom Clean 2-Column Takeaway Cards
    tk_left, tk_right = st.columns(2)
    with tk_left:
        mid_s = weekday_h_stats.get("free_mid_share", 47.1)
        st.markdown(
            f"""
            <div class="editorial-card" style="border-top:3px solid {NAVY};">
                <div class="editorial-card-badge" style="color:{NAVY};">정책 시사점</div>
                <div class="editorial-card-title">핵심 결론 3줄</div>
                <div class="editorial-card-body">
                    <ul>
                        <li><strong>① 낮 집중 반전 → 출퇴근 유료화만으론 한계:</strong> 무임승차의 {mid_s:.1f}%가 낮 10~16시에 몰려 출퇴근 유료화 단독으로는 연 {pa['rev_base']:,.0f}억 원({pa['recovery_pct']:.1f}%)에 그칩니다.</li>
                        <li><strong>② 거점역 쏠림 → 1호선 등 맞춤형 안내·안전 배치:</strong> 고령 주거지 일괄 지원보다 제기동·동묘앞·청량리 등 전통시장·의료 거점역에 승강기·안전 인력을 집중해야 합니다.</li>
                        <li><strong>③ 혼합안 + 단계적 상향 검토:</strong> 출퇴근 탄력요금과 단계적 연령 상향을 결합한 혼합안({sim_target_age}세 기준 연 {pc['rev_base']:,.0f}억 원)에 중앙정부 재정 지원을 병행하는 것이 현실적입니다.</li>
                    </ul>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with tk_right:
        st.markdown(
            f"""
            <div class="editorial-card" style="border-top:3px solid {SLATE_MUTED};">
                <div class="editorial-card-badge" style="color:{SLATE_MUTED};">한계 및 확장 계획</div>
                <div class="editorial-card-title">연구 한계 3가지 · 향후 보완점 2가지</div>
                <div class="editorial-card-body">
                    <strong>연구 한계 (3가지)</strong>
                    <ul>
                        <li><strong>우대권 합산 집계:</strong> 원자료 우대권이 65세+ 노인·장애인·유공자 합산(비노인 18% 가정).</li>
                        <li><strong>기본운임·이탈률 고정:</strong> 현행 기본운임 1,550원·이탈률 20% 고정 가정(거리비례·환승정산·소득별 탄력성 미반영).</li>
                        <li><strong>역 주변 시설 미포함:</strong> 자치구 단위 고령비율만 반영해 역 주변 전통시장·병원 수는 미포함.</li>
                    </ul>
                    <strong>향후 보완점 (2가지)</strong>
                    <ul>
                        <li><strong>역 주변(500m) 전통시장·병원 수 추가:</strong> 역 근처 시장·병원 수를 회귀모형에 더해 거점역 쏠림 원인 정밀화.</li>
                        <li><strong>출발·도착역 이동 경로 데이터 추가:</strong> 어느 역에서 타서 어느 역에 내리는지 실제 이동 동선 확인.</li>
                    </ul>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
