"""100% Plotly chart factory (6 main charts + 1 expander diagnostic chart, zero matplotlib/seaborn)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import stats
from statsmodels.nonparametric.smoothers_lowess import lowess

from src.data_loader import compute_iqr_stats
from src.theme import (
    BG_CARD,
    CHORO_SAND_SCALE,
    FONT_STACK,
    FREE_AMBER,
    NAVY,
    PAID_TEAL,
    RATIO_AMBER_SCALE,
    RESID_COLORSCALE,
    RESID_POS,
    SLATE_DARK,
    SLATE_MUTED,
    ZONE_ORDER,
    ZONE_STYLE,
    get_line_color,
    polish_fig,
)


# ---------------------------------------------------------------------------
# CHART 1 (Tab 1 Hero): Hourly Temporal Reversal (2-Panel 1x2 Subplot)
# ---------------------------------------------------------------------------
def fig_hourly_reversal(
    hourly_view: pd.DataFrame,
    day_type_label: str = "평일",
) -> go.Figure:
    """Chart 1: Paid (commute twin-peak) vs Free (midday peak) curves + hourly free-ratio bars."""
    fig = make_subplots(
        rows=1,
        cols=2,
        column_widths=[0.56, 0.44],
        horizontal_spacing=0.09,
        subplot_titles=(
            "① 시간대별 승차 비중 곡선 (유임 쌍봉 vs 무임 낮 단봉)",
            "② 시간대별 무임비율 (%) — 낮 시간대 집중",
        ),
    )
    if hourly_view.empty:
        return polish_fig(fig, title="시간대별 유·무임 패턴 (데이터 없음)", height=420)

    df = hourly_view.sort_values("hour").copy()
    x_hours = df["hour"].to_numpy()
    x_labels = df["hour_label"].tolist()

    y_paid = df["paid_share_pct"]
    y_free = df["free_share_pct"]
    y_max_l = float(max(y_paid.max(), y_free.max(), 10.0))

    # Subtle shading: midday 10-16h (Amber) & commute 07-09 / 18-20h (soft Teal)
    fig.add_vrect(x0=6.5, x1=8.5, fillcolor="rgba(13, 110, 110, 0.06)", line_width=0, row=1, col=1)
    fig.add_vrect(x0=17.5, x1=19.5, fillcolor="rgba(13, 110, 110, 0.06)", line_width=0, row=1, col=1)
    fig.add_vrect(x0=9.5, x1=15.5, fillcolor="rgba(217, 119, 6, 0.10)", line_width=0, row=1, col=1)

    fig.add_annotation(
        x=12.5,
        y=y_max_l * 1.19,
        text="<b>낮 10~16시 집중</b>",
        showarrow=False,
        font=dict(size=10.5, color=FREE_AMBER),
        row=1,
        col=1,
    )

    # Panel 1 curves (Weeks 4-5 dual Color + Marker Symbol encoding)
    fig.add_trace(
        go.Scatter(
            x=x_hours,
            y=y_paid,
            mode="lines+markers",
            name="유임 승차 비중 (원형)",
            line=dict(color=PAID_TEAL, width=2.5),
            marker=dict(symbol="circle", size=6.5, color=PAID_TEAL),
            customdata=x_labels,
            hovertemplate="%{customdata}<br>유임 비중: <b>%{y:.1f}%</b><extra></extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=x_hours,
            y=y_free,
            mode="lines+markers",
            name="무임 승차 비중 (다이아몬드)",
            line=dict(color=FREE_AMBER, width=3.2),
            marker=dict(symbol="diamond", size=7.5, color=FREE_AMBER),
            customdata=x_labels,
            hovertemplate="%{customdata}<br>무임 비중: <b>%{y:.1f}%</b><extra></extra>",
        ),
        row=1,
        col=1,
    )

    # Peak direct annotations (zero overlap)
    p_idx = int(np.argmax(y_paid.to_numpy()))
    f_idx = int(np.argmax(y_free.to_numpy()))
    p_hr, p_val = int(df["hour"].iloc[p_idx]), float(y_paid.iloc[p_idx])
    f_hr, f_val = int(df["hour"].iloc[f_idx]), float(y_free.iloc[f_idx])

    fig.add_annotation(
        x=p_hr,
        y=p_val,
        text=f"<b>유임 피크 {df['hour_label'].iloc[p_idx]} ({p_val:.1f}%)</b>",
        showarrow=False,
        yshift=14,
        xanchor="left" if p_hr <= 8 else "center",
        font=dict(size=10.5, color=PAID_TEAL),
        bgcolor="rgba(255,255,255,0.88)",
        row=1,
        col=1,
    )
    fig.add_annotation(
        x=f_hr,
        y=f_val,
        text=f"<b>무임 피크 {df['hour_label'].iloc[f_idx]} ({f_val:.1f}%)</b>",
        showarrow=False,
        yshift=15 if abs(f_hr - p_hr) > 2 else -18,
        font=dict(size=10.5, color=FREE_AMBER),
        bgcolor="rgba(255,255,255,0.88)",
        row=1,
        col=1,
    )

    # Panel 2: Hourly free-ratio bars (0-baseline)
    bar_colors = [
        FREE_AMBER if 10 <= h <= 15 else (PAID_TEAL if h in (7, 8, 18, 19) else "#CBD5E1")
        for h in x_hours
    ]
    overall_r = (
        float(df["free_board"].sum()) / float(df["total_board"].sum()) * 100.0
        if float(df["total_board"].sum()) > 0
        else 0.0
    )
    fig.add_trace(
        go.Bar(
            x=x_hours,
            y=df["free_ratio_pct"],
            marker=dict(color=bar_colors, line=dict(width=0)),
            customdata=x_labels,
            hovertemplate="%{customdata}<br>시간대 무임비율: <b>%{y:.1f}%</b><extra></extra>",
            showlegend=False,
        ),
        row=1,
        col=2,
    )
    fig.add_hline(
        y=overall_r,
        line_dash="dot",
        line_color=NAVY,
        line_width=1.5,
        row=1,
        col=2,
    )

    # Band average callouts: 출근 07~09시, 낮 10~16시, 퇴근 18~20시
    y_max_r = float(max(df["free_ratio_pct"].max(), 20.0))
    am_sub = df[df["hour"].isin([7, 8])]
    mid_sub = df[df["hour"].between(10, 15)]
    pm_sub = df[df["hour"].isin([18, 19])]

    if not am_sub.empty and float(am_sub["total_board"].sum()) > 0:
        am_r = float(am_sub["free_board"].sum()) / float(am_sub["total_board"].sum()) * 100.0
        fig.add_annotation(
            x=7.5,
            y=float(am_sub["free_ratio_pct"].max()),
            text=f"<b>출근 {am_r:.1f}%</b>",
            showarrow=False,
            yanchor="bottom",
            yshift=6,
            font=dict(size=10.5, color=PAID_TEAL),
            bgcolor="rgba(255,255,255,0.90)",
            row=1,
            col=2,
        )
    if not mid_sub.empty and float(mid_sub["total_board"].sum()) > 0:
        mid_r = float(mid_sub["free_board"].sum()) / float(mid_sub["total_board"].sum()) * 100.0
        fig.add_annotation(
            x=12.5,
            y=float(mid_sub["free_ratio_pct"].max()),
            text=f"<b>낮 10~16시<br>{mid_r:.1f}%</b>",
            showarrow=False,
            yanchor="bottom",
            yshift=5,
            font=dict(size=10.5, color=FREE_AMBER),
            bgcolor="rgba(255,255,255,0.90)",
            row=1,
            col=2,
        )
    if not pm_sub.empty and float(pm_sub["total_board"].sum()) > 0:
        pm_r = float(pm_sub["free_board"].sum()) / float(pm_sub["total_board"].sum()) * 100.0
        fig.add_annotation(
            x=18.5,
            y=float(pm_sub["free_ratio_pct"].max()),
            text=f"<b>퇴근 {pm_r:.1f}%</b>",
            showarrow=False,
            yanchor="bottom",
            yshift=6,
            font=dict(size=10.5, color=PAID_TEAL),
            bgcolor="rgba(255,255,255,0.90)",
            row=1,
            col=2,
        )

    # Right-margin average line label (never collides with bars)
    fig.add_annotation(
        x=1.01,
        xref="paper",
        xanchor="left",
        y=overall_r,
        yref="y2",
        text=f"<b>일평균<br>{overall_r:.1f}%</b>",
        showarrow=False,
        align="left",
        font=dict(size=10.5, color=NAVY),
    )

    # Odd ticks 05..23시 with tickangle=0 (zero collision)
    odd_hours = [h for h in x_hours if h % 2 == 1 and 5 <= h <= 23]
    tick_text = [df.loc[df["hour"] == h, "hour_label"].iloc[0] for h in odd_hours]
    fig.update_xaxes(tickvals=odd_hours, ticktext=tick_text, tickangle=0, title_text="승차 시간대", row=1, col=1)
    fig.update_xaxes(tickvals=odd_hours, ticktext=tick_text, tickangle=0, title_text="승차 시간대", row=1, col=2)
    fig.update_yaxes(title_text="일일 통행 중 비중 (%)", range=[0, y_max_l * 1.28], row=1, col=1)
    fig.update_yaxes(title_text="시간대 무임비율 (%)", range=[0, y_max_r * 1.28], row=1, col=2)

    polish_fig(
        fig,
        title=f"시간대별 유·무임 반전 패턴 ({day_type_label} 기준)",
        subtitle="주황 = 낮 시간대(10~16시) · 청록 = 출퇴근 시간대(07~09·18~20시) · 2024.01~2026.06 승차 기준",
        height=435,
        hovermode="x unified",
        y_zero=True,
        show_legend=True,
        legend_bottom=True,
        margin=dict(l=54, r=70, t=96, b=92),
    )
    for ann in fig.layout.annotations:
        if ann.text and (ann.text.startswith("①") or ann.text.startswith("②")):
            ann.font.size = 12.2
            ann.font.color = NAVY
    return fig


# ---------------------------------------------------------------------------
# CHART 2 (Tab 1 Secondary): Monthly Trend (64%) + Paid/Free Donut (36%)
# ---------------------------------------------------------------------------
def fig_trend_and_donut(
    monthly_view: pd.DataFrame,
    total_paid: int,
    total_free: int,
    selected_year: int,
    year_label: str,
) -> go.Figure:
    """Chart 2: Single cohesive 1x2 subplot — monthly free-ratio trend + 100% paid/free donut."""
    total_board = max(1, int(total_paid) + int(total_free))
    free_pct = total_free / total_board * 100.0
    total_man = total_board / 1e4
    paid_man = total_paid / 1e4
    free_man = total_free / 1e4

    clean_year_lbl = year_label.replace("(", "").replace(")", "").strip()
    fig = make_subplots(
        rows=1,
        cols=2,
        column_widths=[0.64, 0.36],
        horizontal_spacing=0.07,
        specs=[[{"type": "xy"}, {"type": "domain"}]],
        subplot_titles=(
            "① 월별 무임비율 추이 (2024.01~2026.06)",
            f"② 유·무임 승차 구성비 ({clean_year_lbl})",
        ),
    )

    period_str = "2024.01~2026.06"
    if not monthly_view.empty:
        df = monthly_view.copy()
        df["dt"] = pd.to_datetime(df["year_month"] + "-01", errors="coerce")
        df = df.dropna(subset=["dt"]).sort_values("dt")
        if not df.empty:
            period_str = f"{df['year_month'].iloc[0]} ~ {df['year_month'].iloc[-1]}"
            avg_val = float(df["free_ratio_pct"].mean())
            y_max = float(max(df["free_ratio_pct"].max(), 20.0))

            # Highlight selected year softly
            sel_yr_df = df[df["year"] == int(selected_year)]
            if not sel_yr_df.empty:
                x0 = sel_yr_df["dt"].min() - pd.Timedelta(days=12)
                x1 = sel_yr_df["dt"].max() + pd.Timedelta(days=12)
                fig.add_vrect(
                    x0=x0,
                    x1=x1,
                    fillcolor="rgba(27, 54, 93, 0.06)",
                    line_width=0,
                    row=1,
                    col=1,
                )
                mid_dt = sel_yr_df["dt"].min() + (sel_yr_df["dt"].max() - sel_yr_df["dt"].min()) / 2
                fig.add_annotation(
                    x=mid_dt,
                    y=y_max * 1.24,
                    text=f"<b>선택: {selected_year}년</b>",
                    showarrow=False,
                    font=dict(size=10.5, color=NAVY),
                    row=1,
                    col=1,
                )

            fig.add_trace(
                go.Scatter(
                    x=df["dt"],
                    y=df["free_ratio_pct"],
                    mode="lines+markers",
                    name="월별 무임비율 (%)",
                    line=dict(color=FREE_AMBER, width=2.8),
                    marker=dict(size=4.5, color=FREE_AMBER),
                    hovertemplate="%{x|%Y-%m}<br>무임비율: <b>%{y:.2f}%</b><extra></extra>",
                    showlegend=False,
                ),
                row=1,
                col=1,
            )
            fig.add_hline(
                y=avg_val,
                line_dash="dot",
                line_color=SLATE_MUTED,
                line_width=1.4,
                row=1,
                col=1,
            )
            fig.add_annotation(
                x=df["dt"].iloc[0],
                y=avg_val,
                text=f"기간 평균 {avg_val:.1f}%",
                showarrow=False,
                xanchor="left",
                yanchor="top",
                yshift=-6,
                font=dict(size=10.5, color=SLATE_MUTED),
                bgcolor="rgba(255,255,255,0.86)",
                row=1,
                col=1,
            )
            last_dt = df["dt"].iloc[-1]
            last_val = float(df["free_ratio_pct"].iloc[-1])
            fig.add_annotation(
                x=last_dt,
                y=last_val,
                text=f"<b>최신 {last_val:.1f}%</b>",
                showarrow=False,
                xanchor="right",
                yanchor="bottom",
                yshift=10,
                font=dict(size=11, color=FREE_AMBER),
                bgcolor="rgba(255,255,255,0.88)",
                row=1,
                col=1,
            )
            fig.update_yaxes(title_text="무임 승차 비중 (%)", range=[0, y_max * 1.32], row=1, col=1)
            fig.update_xaxes(title_text="기준 연월", dtick="M6", tickformat="%Y-%m", row=1, col=1)

    # Right Donut (100% mutually exclusive sum, explicit denominator in subtitle & dead-center hole title)
    donut_x = [0.71, 0.96]
    donut_y = [0.06, 0.90]
    cx = 0.5 * (donut_x[0] + donut_x[1])
    fig.add_trace(
        go.Pie(
            labels=["유임 승차", "무임 승차"],
            values=[total_paid, total_free],
            hole=0.62,
            sort=False,
            direction="clockwise",
            automargin=False,
            domain=dict(x=donut_x, y=donut_y),
            marker=dict(colors=[PAID_TEAL, FREE_AMBER], line=dict(color=BG_CARD, width=2.5)),
            texttemplate="%{label}<br><b>%{percent:.1%}</b>",
            textposition="outside",
            textfont=dict(size=11.0, family=FONT_STACK, color=SLATE_DARK),
            title=dict(
                text=(
                    f"<b>무임 {free_pct:.1f}%</b><br>"
                    f"<span style='font-size:10.5px;color:{SLATE_MUTED};'>총 {total_man:,.0f}만</span>"
                ),
                position="middle center",
                font=dict(size=14.5, color=FREE_AMBER, family=FONT_STACK),
            ),
            hovertemplate="<b>%{label}</b><br>승차량: %{value:,.0f}명<br>구성비: %{percent}<extra></extra>",
            showlegend=False,
        )
    )

    polish_fig(
        fig,
        title="월별 무임비율 추이와 유·무임 승차 구성비",
        subtitle=(
            f"좌: {period_str} 월별 추이 (선택 연도 음영) · 우: 상호배타 2항목 합계 100%<br>"
            f"분모({year_label} 선택 구간): 총 승차 {total_man:,.0f}만 명 (유임 {paid_man:,.0f}만 + 무임 {free_man:,.0f}만 · 승차 기준)"
        ),
        height=410,
        hovermode="closest",
        y_zero=True,
        show_legend=False,
        margin=dict(l=54, r=44, t=114, b=46),
    )
    # Reposition right subplot title directly over donut center & style both cleanly
    for ann in fig.layout.annotations:
        if ann.text and ann.text.startswith("①"):
            ann.font.size = 12.2
            ann.font.color = NAVY
            ann.y = 1.01
        elif ann.text and ann.text.startswith("②"):
            ann.font.size = 12.2
            ann.font.color = NAVY
            ann.x = cx
            ann.xanchor = "center"
            ann.y = 1.01
    return fig


# ---------------------------------------------------------------------------
# CHART 3 (Tab 2 Row 1 Left): Line-Level Boxplot + Q3+1.5*IQR Upper Fence
# ---------------------------------------------------------------------------
def fig_line_boxplot(view: pd.DataFrame) -> go.Figure:
    """Chart 3: Week 9 line boxplot with Q3+1.5*IQR dashed fence & outlier station callouts."""
    fig = go.Figure()
    if view.empty:
        return polish_fig(fig, title="호선별 무임비율 분포 (데이터 없음)", height=400)

    df = view.dropna(subset=["free_ratio_pct"]).copy()
    line_order = (
        df.groupby("line_name")["free_ratio_pct"]
        .median()
        .sort_values(ascending=False)
        .index.tolist()
    )
    iqr = compute_iqr_stats(df["free_ratio_pct"])
    overall_med = iqr["median"]
    upper_fence = iqr["upper_fence"]

    for ln in line_order:
        sub = df[df["line_name"] == ln]
        color = get_line_color(ln)
        hover_txt = [
            f"<b>{r['station_name']} ({r['line_name']})</b><br>"
            f"자치구: {r['district']} ({r['zone_type']})<br>"
            f"무임비율: <b>{r['free_ratio_pct']:.1f}%</b><br>"
            f"월평균 무임: {r['avg_monthly_free']:,.0f}명"
            for _, r in sub.iterrows()
        ]
        fig.add_trace(
            go.Box(
                y=sub["free_ratio_pct"],
                name=ln,
                boxpoints="outliers",
                marker=dict(color=color, size=6.0, opacity=0.80),
                line=dict(color=color, width=1.8),
                fillcolor="rgba(255,255,255,0.45)",
                text=hover_txt,
                hovertemplate="%{text}<extra></extra>",
                showlegend=False,
            )
        )

    # Highlight Q3+1.5*IQR outlier hub stations with crisp Terracotta markers & non-overlapping labels
    outliers = (
        df[df["free_ratio_pct"] > upper_fence].sort_values("free_ratio_pct", ascending=False)
        if np.isfinite(upper_fence)
        else df.iloc[0:0]
    )
    if not outliers.empty:
        out_hover = [
            f"<b>★ 거점역 이상치: {r['station_name']} ({r['line_name']})</b><br>"
            f"자치구: {r['district']} ({r['zone_type']})<br>"
            f"무임비율: <b>{r['free_ratio_pct']:.1f}%</b> (상한 {upper_fence:.1f}% 초과)"
            for _, r in outliers.iterrows()
        ]
        fig.add_trace(
            go.Scatter(
                x=outliers["line_name"],
                y=outliers["free_ratio_pct"],
                mode="markers",
                marker=dict(color=RESID_POS, size=8.5, line=dict(color=BG_CARD, width=1.2)),
                text=out_hover,
                hovertemplate="%{text}<extra></extra>",
                showlegend=False,
            )
        )
        # Smart anti-collision for up to top 4 outlier labels
        placed_by_line: dict[str, list[float]] = {}
        for _, r in outliers.head(4).iterrows():
            ln = str(r["line_name"])
            val = float(r["free_ratio_pct"])
            prev_vals = placed_by_line.get(ln, [])
            yshift = 0
            if prev_vals and abs(prev_vals[-1] - val) < 4.5:
                yshift = -8
            elif len(outliers[outliers["line_name"] == ln]) >= 2 and not prev_vals:
                yshift = 6
            placed_by_line.setdefault(ln, []).append(val)

            is_last_x = (ln == line_order[-1]) and len(line_order) > 1
            fig.add_annotation(
                x=ln,
                y=val,
                text=f"<b>{r['station_name']} {val:.1f}%</b>",
                showarrow=False,
                xshift=-10 if is_last_x else 10,
                xanchor="right" if is_last_x else "left",
                yshift=yshift,
                font=dict(size=10.8, color=RESID_POS),
                bgcolor="rgba(255,255,255,0.90)",
            )

    # Reference lines with right-margin labels (zero overlap with boxes)
    if np.isfinite(upper_fence):
        fig.add_hline(y=upper_fence, line_dash="dash", line_color=RESID_POS, line_width=1.6)
        fig.add_annotation(
            x=1.01,
            xref="paper",
            xanchor="left",
            y=upper_fence,
            yref="y",
            text=f"<b>이상치 상한<br>{upper_fence:.1f}%</b>",
            showarrow=False,
            align="left",
            font=dict(size=10.5, color=RESID_POS),
        )
    if np.isfinite(overall_med):
        fig.add_hline(y=overall_med, line_dash="dot", line_color=NAVY, line_width=1.5)
        med_yshift = -10 if (np.isfinite(upper_fence) and abs(upper_fence - overall_med) < 5.0) else 0
        fig.add_annotation(
            x=1.01,
            xref="paper",
            xanchor="left",
            y=overall_med,
            yref="y",
            yshift=med_yshift,
            text=f"<b>전체 중앙값<br>{overall_med:.1f}%</b>",
            showarrow=False,
            align="left",
            font=dict(size=10.5, color=NAVY),
        )

    y_top = float(max(df["free_ratio_pct"].max(), upper_fence if np.isfinite(upper_fence) else 0.0, 20.0)) * 1.15
    fig.update_yaxes(range=[0, y_top])

    return polish_fig(
        fig,
        title="호선별 역별 무임비율 분포와 이상치 거점역",
        subtitle=f"중앙값 내림차순 · 주황 점선 = Q3+1.5×IQR 상한선({upper_fence:.1f}%) · 이상치 {len(outliers)}개역 강조",
        xaxis_title="노선명",
        yaxis_title="역별 무임 승차 비중 (%)",
        height=405,
        hovermode="closest",
        y_zero=True,
        show_legend=False,
        margin=dict(l=54, r=96, t=84, b=48),
    )


# ---------------------------------------------------------------------------
# CHART 4 (Tab 2 Row 2 Left): Seoul 25-District Map (Residual / Actual Ratio)
# ---------------------------------------------------------------------------
def fig_seoul_map(
    map_df: pd.DataFrame,
    district_year_df: pd.DataFrame,
    geojson_data: dict[str, Any],
    map_mode: str = "예측 대비 초과 무임(잔차)",
) -> go.Figure:
    """Chart 4: Seoul 25-district senior-rate choropleth + station scatter map."""
    fig = go.Figure()

    # 1. Background 25-district senior-rate choropleth (soft sand/ivory)
    if not district_year_df.empty and geojson_data:
        d_df = district_year_df.copy()
        feats = geojson_data.get("features", []) if isinstance(geojson_data, dict) else []
        first_props = feats[0].get("properties", {}) if feats else {}
        fid_key = "properties.district" if "district" in first_props else "properties.name"

        fig.add_trace(
            go.Choroplethmap(
                geojson=geojson_data,
                locations=d_df["district"],
                z=d_df["senior_rate_pct"].fillna(0.0),
                featureidkey=fid_key,
                colorscale=CHORO_SAND_SCALE,
                marker=dict(opacity=0.60, line=dict(width=1.0, color="#94A3B8")),
                showscale=False,
                hovertemplate="<b>%{location}</b><br>자치구 65세+ 고령비율: <b>%{z:.1f}%</b><extra></extra>",
                name="자치구 고령비율",
            )
        )

    # 2. Station markers
    geo_valid = map_df.dropna(subset=["lat", "lon"]).copy()
    has_resid = "residual_pct" in geo_valid.columns and geo_valid["residual_pct"].notna().any()
    use_resid = map_mode.startswith("예측") and has_resid

    if not geo_valid.empty:
        raw_s = np.sqrt(geo_valid["avg_monthly_board"].clip(lower=1.0))
        s_min, s_max = float(raw_s.min()), float(raw_s.max())
        sizes = 7.0 + 11.0 * (raw_s - s_min) / (s_max - s_min) if s_max > s_min else np.full(len(geo_valid), 9.5)

        if use_resid:
            color_vals = geo_valid["residual_pct"]
            max_abs = float(max(np.abs(color_vals).quantile(0.96), 4.0))
            marker_cfg = dict(
                size=sizes,
                color=color_vals,
                colorscale=RESID_COLORSCALE,
                cmid=0.0,
                cmin=-max_abs,
                cmax=max_abs,
                opacity=0.92,
                colorbar=dict(
                    title="잔차<br>(%p)",
                    x=1.01,
                    len=0.72,
                    thickness=12,
                    tickfont=dict(size=10, family=FONT_STACK),
                ),
            )
            title = "서울시 역별 예측 대비 초과 무임(잔차) 지도"
            subtitle = "배경: 자치구 고령비율 · 점: 역별 무임 잔차<br>주황(+): 예측 초과 거점역 · 청록(-): 저무임 대조"
            hover_texts = [
                (
                    f"<b>{r['station_name']} ({r['line_name']})</b><br>"
                    f"자치구: {r['district']} ({r['zone_type']}) · 고령 {r['district_senior_rate_pct']:.1f}%<br>"
                    f"실제 무임: <b>{r['free_ratio_pct']:.1f}%</b> | 예측: {r['predicted_pct']:.1f}%<br>"
                    f"예측 대비 잔차: <b>{r['residual_pct']:+.1f}%p</b>"
                )
                for _, r in geo_valid.iterrows()
            ]
        else:
            marker_cfg = dict(
                size=sizes,
                color=geo_valid["free_ratio_pct"],
                colorscale=RATIO_AMBER_SCALE,
                opacity=0.92,
                colorbar=dict(
                    title="무임<br>(%)",
                    x=1.01,
                    len=0.72,
                    thickness=12,
                    tickfont=dict(size=10, family=FONT_STACK),
                ),
            )
            title = "서울시 25개 자치구 역별 실제 무임비율 지도"
            subtitle = "배경: 자치구 65세+ 고령비율 · 점 크기: 승차 규모<br>점 색상: 역별 실제 무임비율 (%) — 진할수록 높음"
            hover_texts = [
                (
                    f"<b>{r['station_name']} ({r['line_name']})</b><br>"
                    f"자치구: {r['district']} ({r['zone_type']}) · 고령 {r['district_senior_rate_pct']:.1f}%<br>"
                    f"실제 무임비율: <b>{r['free_ratio_pct']:.1f}%</b><br>"
                    f"월평균 승차: {r['avg_monthly_board']:,.0f}명"
                )
                for _, r in geo_valid.iterrows()
            ]

        fig.add_trace(
            go.Scattermap(
                lat=geo_valid["lat"],
                lon=geo_valid["lon"],
                mode="markers",
                marker=marker_cfg,
                text=hover_texts,
                hovertemplate="%{text}<extra></extra>",
                name="지하철역",
            )
        )
    else:
        title = "서울시 역별 지도 (표시할 좌표 없음)"
        subtitle = ""

    fig.update_layout(
        map=dict(
            style="carto-positron",
            center=dict(lat=37.5642, lon=126.9950),
            zoom=10.1,
        ),
        height=465,
        paper_bgcolor=BG_CARD,
        font=dict(family=FONT_STACK, size=12, color=SLATE_DARK),
        title=dict(
            text=(
                f"<b>{title}</b><br>"
                f"<span style='font-size:11.5px;color:{SLATE_MUTED};font-weight:400;'>{subtitle}</span>"
            ),
            x=0.01,
            xanchor="left",
            xref="container",
            y=1.0,
            yanchor="top",
            yref="container",
            pad=dict(t=14),
            font=dict(size=14.0, color=SLATE_DARK, family=FONT_STACK),
        ),
        showlegend=False,
        margin=dict(l=8, r=8, t=96, b=46),
    )
    return fig


# ---------------------------------------------------------------------------
# CHART 5 (Tab 2 Row 2 Right): Senior Rate vs Station Free Ratio + 95% CI
# ---------------------------------------------------------------------------
def fig_regression_scatter(
    model_a: dict[str, Any],
    curve_df: pd.DataFrame,
    r2_multi_pct: float | None = None,
) -> go.Figure:
    """Chart 5: District senior rate vs station free ratio scatter + in-sample 95% CI (NO 95% PI)."""
    fig = go.Figure()
    if not model_a.get("ok"):
        return polish_fig(fig, title="자치구 고령비율 vs 역별 무임비율 (표본 부족)", height=465)

    df = model_a["fitted_df"].copy()

    # 1. Strictly in-sample [min(X), max(X)] 95% CI ribbon + OLS regression line (NO PI clutter)
    if not curve_df.empty:
        cx = curve_df["x"].to_numpy()
        fig.add_trace(
            go.Scatter(
                x=np.concatenate([cx, cx[::-1]]),
                y=np.concatenate([curve_df["ci_high"].to_numpy(), curve_df["ci_low"].to_numpy()[::-1]]),
                fill="toself",
                fillcolor="rgba(27, 54, 93, 0.17)",
                line=dict(color="rgba(27, 54, 93, 0.0)"),
                name="95% 신뢰구간(CI)",
                hoverinfo="skip",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=cx,
                y=curve_df["mean"],
                mode="lines",
                name="단순회귀 추세선",
                line=dict(color=NAVY, width=2.8),
                hovertemplate="자치구 고령비율: %{x:.1f}%<br>단순회귀 예측: <b>%{y:.1f}%</b><extra></extra>",
            )
        )

    # 2. Zone-encoded scatter points (Color + Marker Symbol simultaneously)
    for zone in ZONE_ORDER:
        sub = df[df["zone_type"] == zone]
        if sub.empty:
            continue
        style = ZONE_STYLE.get(zone, {"color": SLATE_MUTED, "symbol": "circle"})
        hover_txt = [
            (
                f"<b>{r['station_name']} ({r['line_name']})</b><br>"
                f"자치구: {r['district']} ({r['zone_type']})<br>"
                f"자치구 고령비율: {r['district_senior_rate_pct']:.1f}%<br>"
                f"역 무임비율: <b>{r['free_ratio_pct']:.1f}%</b><br>"
                f"월평균 승차: {r['avg_monthly_board']:,.0f}명"
            )
            for _, r in sub.iterrows()
        ]
        fig.add_trace(
            go.Scatter(
                x=sub["district_senior_rate_pct"],
                y=sub["free_ratio_pct"],
                mode="markers",
                name=zone,
                marker=dict(
                    color=style["color"],
                    symbol=style["symbol"],
                    size=7.8,
                    opacity=0.84,
                    line=dict(color=BG_CARD, width=0.6),
                ),
                text=hover_txt,
                hovertemplate="%{text}<extra></extra>",
            )
        )

    # 3. Highlight Top-3 hub stations cleanly (showarrow=False, non-overlapping)
    top3 = df.nlargest(3, "free_ratio_pct")
    x_mid = float(df["district_senior_rate_pct"].median())
    for idx, (_, r) in enumerate(top3.iterrows()):
        xv = float(r["district_senior_rate_pct"])
        yv = float(r["free_ratio_pct"])
        fig.add_annotation(
            x=xv,
            y=yv,
            text=f"<b>{r['station_name']} {yv:.1f}%</b>",
            showarrow=False,
            xanchor="right" if xv > x_mid + 1.8 else "left",
            xshift=-8 if xv > x_mid + 1.8 else 8,
            yshift=4 if idx == 0 else (-2 if idx == 1 else 4),
            font=dict(size=10.5, color=RESID_POS),
            bgcolor="rgba(255,255,255,0.88)",
        )

    r2_a = model_a["r2"] * 100.0
    if r2_multi_pct is not None and r2_a > 0:
        mult_txt = f" ({r2_multi_pct / r2_a:.0f}배↑)" if (r2_multi_pct / r2_a) >= 1.5 else ""
        sub_line2 = f"고령비율 단독 R²={r2_a:.1f}% → 다중 모형 R²={r2_multi_pct:.1f}%{mult_txt}"
    elif r2_multi_pct is not None:
        sub_line2 = f"고령비율 단독 R²={r2_a:.1f}% → 다중 모형 R²={r2_multi_pct:.1f}%"
    else:
        sub_line2 = f"고령비율 단독 R²={r2_a:.1f}%"

    y_top = float(max(df["free_ratio_pct"].max(), 30.0)) * 1.14
    fig.update_yaxes(range=[0, y_top])

    return polish_fig(
        fig,
        title="자치구 고령비율 vs 역별 무임비율 산점도",
        subtitle=f"관측 범위 내 95% CI (외삽 금지)<br>{sub_line2}",
        xaxis_title="자치구 65세 이상 고령인구 비율 (%)",
        yaxis_title="역별 무임 승차 비중 (%)",
        height=465,
        hovermode="closest",
        y_zero=True,
        show_legend=True,
        legend_bottom=True,
        margin=dict(l=54, r=18, t=96, b=90),
    )


# ---------------------------------------------------------------------------
# CHART 6 (Tab 3 Main): Clean 3-Bar Policy Revenue Comparison (NO error bars)
# ---------------------------------------------------------------------------
def fig_policy_revenue_bar(sim_result: dict[str, Any]) -> go.Figure:
    """Chart 6: Full-width clean 3-bar policy revenue comparison with 0-baseline & direct labels."""
    pa = sim_result["policy_a"]
    pb = sim_result["policy_b"]
    pc = sim_result["policy_c"]
    p = sim_result["params"]

    labels = [
        f"대안 A · 출퇴근 유료화<br>{p['peak_window_label']} · {p['peak_fare_ratio_pct']:.0f}% 요금",
        f"대안 B · 연령 상향<br>65 → {p['target_age']}세 · 비노인 보호",
        "대안 C · 혼합안<br>교집합 중복 제외",
    ]
    bases = [pa["rev_base"], pb["rev_base"], pc["rev_base"]]
    recs = [pa["recovery_pct"], pb["recovery_pct"], pc["recovery_pct"]]
    affs = [pa["affected_pct"], pb["affected_pct"], pc["affected_pct"]]
    colors = [PAID_TEAL, FREE_AMBER, NAVY]

    fig = go.Figure(
        go.Bar(
            x=labels,
            y=bases,
            width=0.46,
            marker=dict(color=colors, line=dict(width=0)),
            customdata=np.column_stack([recs, affs]),
            hovertemplate=(
                "<b>%{x}</b><br>"
                "연간 추정 수익 개선: <b>%{y:,.1f}억 원</b><br>"
                "무임 환산액 보전률: <b>%{customdata[0]:.1f}%</b><br>"
                "영향 받는 무임 통행 비중: %{customdata[1]:.1f}%<extra></extra>"
            ),
            showlegend=False,
        )
    )

    for lbl, val, rec in zip(labels, bases, recs):
        fig.add_annotation(
            x=lbl,
            y=val,
            text=f"<b>{val:,.1f}억</b><br><span style='font-size:11.5px;color:{SLATE_MUTED};'>보전 {rec:.1f}%</span>",
            showarrow=False,
            yanchor="bottom",
            yshift=8,
            align="center",
            font=dict(size=14, color=SLATE_DARK),
        )

    y_top = max(max(bases) * 1.32, 120.0)
    fig.update_yaxes(range=[0, y_top])

    return polish_fig(
        fig,
        title="정책 대안별 연간 추정 수익 개선액 비교 (억 원/년)",
        subtitle=(
            f"선택 구간 연간 무임 운임환산액 {sim_result['total_fare_equiv_eok']:,.0f}억 원 기준 · "
            f"대안 C 중복 제거 {pc['overlap_rev_removed_eok']:,.1f}억 원 반영 · 0 기준선"
        ),
        xaxis_title="",
        yaxis_title="연간 추정 수익 개선액 (억 원)",
        height=395,
        hovermode="closest",
        y_zero=True,
        show_legend=False,
        margin=dict(l=58, r=28, t=86, b=58),
    )


# ---------------------------------------------------------------------------
# EXPANDER DIAGNOSTIC CHART (Tab 2 Collapsed Expander — Week 7 LINE Visuals)
# ---------------------------------------------------------------------------
def fig_line_diagnostics(model_b: dict[str, Any]) -> go.Figure:
    """Collapsed expander chart: 1x2 Residual vs Fitted + Normal Q-Q Plot (Week 7)."""
    fig = make_subplots(
        rows=1,
        cols=2,
        horizontal_spacing=0.10,
        subplot_titles=("① 선형성·등분산성: 잔차 vs 예측값", "② 정규성: 표준화 잔차 Q-Q 플롯"),
    )
    if not model_b.get("ok"):
        return polish_fig(fig, title="회귀 잔차 진단 (표본 부족)", height=340)

    df = model_b["fitted_df"]
    x_fit = df["predicted_pct"].to_numpy(dtype=float)
    y_res = df["residual_pct"].to_numpy(dtype=float)

    # Panel 1: Residual vs Fitted
    fig.add_trace(
        go.Scatter(
            x=x_fit,
            y=y_res,
            mode="markers",
            name="역별 잔차",
            marker=dict(color=PAID_TEAL, size=6.5, opacity=0.78),
            customdata=np.stack([df["station_name"], df["line_name"]], axis=-1),
            hovertemplate="<b>%{customdata[0]} (%{customdata[1]})</b><br>예측: %{x:.1f}%<br>잔차: <b>%{y:+.1f}%p</b><extra></extra>",
            showlegend=False,
        ),
        row=1,
        col=1,
    )
    if len(x_fit) >= 12 and np.std(x_fit) > 1e-9:
        try:
            sm_xy = lowess(y_res, x_fit, frac=0.45, return_sorted=True)
            fig.add_trace(
                go.Scatter(
                    x=sm_xy[:, 0],
                    y=sm_xy[:, 1],
                    mode="lines",
                    name="LOWESS 추세",
                    line=dict(color=NAVY, width=2.2),
                    hoverinfo="skip",
                    showlegend=False,
                ),
                row=1,
                col=1,
            )
        except Exception:
            pass
    fig.add_hline(y=0.0, line_dash="dot", line_color=SLATE_DARK, line_width=1.4, row=1, col=1)

    # Panel 2: Normal Q-Q Plot
    std_r = df["std_resid"].dropna().to_numpy(dtype=float)
    if len(std_r) >= 3:
        (osm, osr), (slope, intercept, _) = stats.probplot(std_r, dist="norm")
        line_x = np.array([float(np.min(osm)), float(np.max(osm))])
        line_y = slope * line_x + intercept
        fig.add_trace(
            go.Scatter(
                x=line_x,
                y=line_y,
                mode="lines",
                line=dict(color=NAVY, width=1.8, dash="dash"),
                hoverinfo="skip",
                showlegend=False,
            ),
            row=1,
            col=2,
        )
        fig.add_trace(
            go.Scatter(
                x=osm,
                y=osr,
                mode="markers",
                marker=dict(color=FREE_AMBER, size=6.5, opacity=0.80),
                hovertemplate="이론 분위수: %{x:.2f}<br>표준화 잔차: <b>%{y:.2f}</b><extra></extra>",
                showlegend=False,
            ),
            row=1,
            col=2,
        )

    fig.update_xaxes(title_text="예측 무임비율 (%)", row=1, col=1)
    fig.update_yaxes(title_text="잔차 (%p)", row=1, col=1)
    fig.update_xaxes(title_text="이론 정규 분위수", row=1, col=2)
    fig.update_yaxes(title_text="표준화 잔차", row=1, col=2)

    polish_fig(
        fig,
        title="다중회귀(Model B) 잔차 시각 진단",
        subtitle="좌: 0 기준선 주위 무작위 분포 점검 · 우: 우상단 이탈은 제기동·동묘앞·청량리 거점역 꼬리 반영",
        height=355,
        hovermode="closest",
        show_legend=False,
        margin=dict(l=52, r=20, t=84, b=46),
    )
    for ann in fig.layout.annotations:
        if ann.text and (ann.text.startswith("①") or ann.text.startswith("②")):
            ann.font.size = 12
            ann.font.color = NAVY
    return fig
