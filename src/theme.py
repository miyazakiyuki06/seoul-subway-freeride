"""Editorial design system, semantic palette, HTML components, and Week-10 Plotly polish."""

from __future__ import annotations

import html
from typing import Any

import plotly.graph_objects as go
import streamlit as st

# ---------------------------------------------------------------------------
# 1. Core Semantic Palette (Non-political, High-contrast Editorial Wayfinding)
# ---------------------------------------------------------------------------
BG_CANVAS = "#F7F8FA"
BG_CARD = "#FFFFFF"
BORDER_LIGHT = "#E2E8F0"
GRID_LIGHT = "#EEF2F6"

NAVY = "#1B365D"
SLATE_DARK = "#0F172A"
SLATE_TEXT = "#334155"
SLATE_MUTED = "#64748B"
SLATE_FAINT = "#CBD5E1"

PAID_TEAL = "#0D6E6E"
FREE_AMBER = "#D97706"

RESID_NEG = "#0E7490"
RESID_MID = "#F8FAFC"
RESID_POS = "#C2410C"
RESID_COLORSCALE: list[list[Any]] = [
    [0.0, RESID_NEG],
    [0.5, RESID_MID],
    [1.0, RESID_POS],
]

CHORO_SAND_SCALE: list[list[Any]] = [
    [0.0, "#F8FAFC"],
    [0.35, "#EFECE4"],
    [0.7, "#DDD4C3"],
    [1.0, "#B7A88E"],
]

RATIO_AMBER_SCALE: list[list[Any]] = [
    [0.0, "#FEF3C7"],
    [0.45, "#F59E0B"],
    [0.8, "#D97706"],
    [1.0, "#9A3412"],
]

FONT_STACK = (
    '"Pretendard", "Noto Sans KR", "Apple SD Gothic Neo", '
    '"Malgun Gothic", -apple-system, BlinkMacSystemFont, sans-serif'
)

# Official Seoul Metro Line Colors (Lines 1-8)
LINE_COLORS: dict[str, str] = {
    "1호선": "#0052A4",
    "2호선": "#00A84D",
    "3호선": "#EF7C1C",
    "4호선": "#00A5DE",
    "5호선": "#996CAC",
    "6호선": "#CD7C2F",
    "7호선": "#747F00",
    "8호선": "#E6186C",
}

# Weeks 4-5 Simultaneous Color + Marker Symbol Encoding for Seoul 5 Zones
ZONE_ORDER: list[str] = ["도심권", "동북권", "서북권", "서남권", "동남권"]
ZONE_STYLE: dict[str, dict[str, str]] = {
    "도심권": {"color": "#C2410C", "symbol": "diamond"},
    "동북권": {"color": "#D97706", "symbol": "square"},
    "서북권": {"color": "#6D28D9", "symbol": "triangle-up"},
    "서남권": {"color": "#0284C7", "symbol": "circle"},
    "동남권": {"color": "#0D6E6E", "symbol": "x"},
}


def get_line_color(line_name: str) -> str:
    """Return official Seoul transit color for a line, with safe neutral fallback."""
    return LINE_COLORS.get(str(line_name), SLATE_MUTED)


# ---------------------------------------------------------------------------
# 2. Global Editorial CSS Injection
# ---------------------------------------------------------------------------
def inject_editorial_css() -> None:
    """Apply Seoul Transit Editorial Briefing visual styling (light theme preserved)."""
    st.markdown(
        f"""
        <style>
        @import url('https://cdn.jsdelivr.net/gh/orioncactus/pretendard/dist/web/static/pretendard.css');

        html, body, [class*="css"] {{
            font-family: {FONT_STACK};
            color: {SLATE_DARK};
        }}

        .stApp {{
            background-color: {BG_CANVAS};
            color: {SLATE_DARK};
        }}

        /* Keep native widgets readable even if a viewer forces dark mode */
        header[data-testid="stHeader"] {{
            background-color: {BG_CANVAS} !important;
            border-bottom: 1px solid {BORDER_LIGHT};
        }}
        .stApp [data-testid="stWidgetLabel"] p,
        .stApp [data-testid="stWidgetLabel"] label,
        .stApp label,
        .stApp [data-testid="stCaptionContainer"],
        .stApp [data-testid="stMarkdownContainer"],
        .stApp [data-testid="stExpander"] summary,
        .stApp [data-testid="stExpander"] summary p,
        .stApp div[role="radiogroup"] label p,
        .stApp [data-testid="stCheckbox"] label p,
        .stApp [data-testid="stTickBarMin"],
        .stApp [data-testid="stTickBarMax"],
        .stApp [data-testid="stSliderThumbValue"],
        .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5 {{
            color: {SLATE_DARK} !important;
        }}
        .stApp [data-testid="stCaptionContainer"] {{
            color: {SLATE_MUTED} !important;
        }}
        .stApp [data-baseweb="select"] > div,
        .stApp [data-baseweb="input"] > div,
        .stApp [data-baseweb="input"] input,
        .stApp [data-testid="stTextInput"] input {{
            background-color: {BG_CARD} !important;
            color: {SLATE_DARK} !important;
            border-color: {BORDER_LIGHT} !important;
        }}
        .stApp [data-baseweb="select"] span,
        .stApp [data-baseweb="select"] div[value] {{
            color: {SLATE_DARK};
        }}
        /* Multiselect chips: #1B365D navy chip + white text + white x */
        .stApp [data-baseweb="tag"] {{
            background-color: {NAVY} !important;
            border: none !important;
        }}
        .stApp [data-baseweb="tag"] span,
        .stApp [data-baseweb="tag"] span[title],
        .stApp [data-baseweb="tag"] div {{
            color: #FFFFFF !important;
        }}
        .stApp [data-baseweb="tag"] svg {{
            fill: #FFFFFF !important;
            color: #FFFFFF !important;
        }}
        div[data-baseweb="popover"] ul,
        div[data-baseweb="popover"] li {{
            background-color: {BG_CARD} !important;
            color: {SLATE_DARK} !important;
        }}
        .stApp [data-testid="stExpander"] details {{
            background-color: {BG_CARD} !important;
            border: 1px solid {BORDER_LIGHT} !important;
            border-radius: 8px;
        }}
        .stApp [data-testid="stDownloadButton"] button,
        .stApp [data-testid="stBaseButton-secondary"] {{
            background-color: {BG_CARD} !important;
            color: {NAVY} !important;
            border: 1px solid #CBD5E1 !important;
            font-weight: 600 !important;
        }}
        .stApp [data-testid="stBaseButton-secondary"]:hover {{
            border-color: {NAVY} !important;
            background-color: #F1F5F9 !important;
        }}
        .stApp [data-testid="stPlotlyChart"] {{
            margin-bottom: 0.75rem;
            overflow: hidden;
        }}
        .stApp [data-testid="stPlotlyChart"] .js-plotly-plot {{
            padding-bottom: 8px;
        }}

        section[data-testid="stSidebar"] {{
            background-color: {BG_CARD};
            border-right: 1px solid {BORDER_LIGHT};
        }}

        section[data-testid="stSidebar"] .stMarkdown h2,
        section[data-testid="stSidebar"] .stMarkdown h3 {{
            color: {NAVY};
            font-size: 0.96rem;
            letter-spacing: -0.01em;
            margin-top: 0.25rem;
        }}

        .block-container {{
            padding-top: 3.9rem;
            padding-bottom: 2.4rem;
            max-width: 1360px;
        }}

        /* Editorial Masthead */
        .editorial-masthead {{
            background: {BG_CARD};
            border: 1px solid {BORDER_LIGHT};
            border-radius: 10px;
            overflow: hidden;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
            margin-bottom: 0.85rem;
        }}
        .metro-ribbon {{
            height: 4px;
            width: 100%;
            background: linear-gradient(
                90deg,
                #0052A4 0% 12.5%,
                #00A84D 12.5% 25%,
                #EF7C1C 25% 37.5%,
                #00A5DE 37.5% 50%,
                #996CAC 50% 62.5%,
                #CD7C2F 62.5% 75%,
                #747F00 75% 87.5%,
                #E6186C 87.5% 100%
            );
        }}
        .masthead-body {{
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            align-items: center;
            gap: 0.8rem;
            padding: 0.9rem 1.25rem 0.95rem 1.25rem;
        }}
        .masthead-eyebrow {{
            font-size: 0.74rem;
            font-weight: 700;
            letter-spacing: 0.02em;
            color: {NAVY};
            margin-bottom: 0.2rem;
        }}
        .stApp .editorial-masthead h1.masthead-title {{
            font-size: 1.56rem !important;
            font-weight: 800 !important;
            color: {SLATE_DARK} !important;
            letter-spacing: -0.025em !important;
            line-height: 1.28 !important;
            padding: 0 !important;
            margin: 0 !important;
        }}
        .masthead-subtitle {{
            font-size: 0.88rem;
            color: {SLATE_MUTED};
            margin-top: 0.22rem;
            line-height: 1.4;
        }}
        .masthead-badges {{
            display: flex;
            flex-wrap: wrap;
            gap: 0.45rem;
            align-items: center;
            justify-content: flex-end;
        }}
        .meta-badge {{
            background: #F1F5F9;
            border: 1px solid {BORDER_LIGHT};
            color: {NAVY};
            font-size: 0.78rem;
            font-weight: 600;
            padding: 0.3rem 0.65rem;
            border-radius: 6px;
            white-space: nowrap;
            font-variant-numeric: tabular-nums;
        }}
        .meta-badge.target {{
            background: #EFF6FF;
            border-color: #BFDBFE;
            color: {NAVY};
        }}

        /* Underline Navigation Tabs (3 clean tabs) */
        div[data-testid="stTabs"] [data-baseweb="tab-list"] {{
            gap: 0.35rem;
            flex-wrap: wrap;
            border-bottom: 1px solid {BORDER_LIGHT};
            background: transparent;
            padding-bottom: 0;
            margin-bottom: 0.85rem;
        }}
        div[data-testid="stTabs"] button[data-baseweb="tab"] {{
            background-color: transparent !important;
            border: none !important;
            border-bottom: 3px solid transparent !important;
            border-radius: 0 !important;
            padding: 0.65rem 1.05rem !important;
            color: {SLATE_MUTED} !important;
            font-weight: 600 !important;
            font-size: 0.95rem !important;
            white-space: nowrap;
            transition: color 0.15s ease, border-color 0.15s ease;
        }}
        div[data-testid="stTabs"] button[data-baseweb="tab"]:hover {{
            color: {NAVY} !important;
        }}
        div[data-testid="stTabs"] button[data-baseweb="tab"][aria-selected="true"] {{
            color: {NAVY} !important;
            border-bottom: 3px solid {NAVY} !important;
            font-weight: 800 !important;
        }}
        div[data-testid="stTabs"] [data-baseweb="tab-highlight"] {{
            background-color: {NAVY} !important;
            height: 3px !important;
        }}

        /* KPI Strip Cards (3 crisp cards) */
        .kpi-card {{
            background: {BG_CARD};
            border: 1px solid {BORDER_LIGHT};
            border-top: 3px solid {NAVY};
            border-radius: 8px;
            padding: 0.9rem 1.1rem;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
            height: 100%;
        }}
        .kpi-label {{
            font-size: 0.80rem;
            font-weight: 700;
            color: {SLATE_MUTED};
            letter-spacing: -0.01em;
            margin-bottom: 0.28rem;
        }}
        .kpi-value {{
            font-size: 1.72rem;
            font-weight: 800;
            color: {SLATE_DARK};
            font-variant-numeric: tabular-nums;
            line-height: 1.2;
        }}
        .kpi-subtext {{
            font-size: 0.80rem;
            color: {SLATE_TEXT};
            margin-top: 0.34rem;
            line-height: 1.38;
            font-variant-numeric: tabular-nums;
        }}

        /* 1-Line Plain-Korean Insight & Warning Banners */
        .insight-banner {{
            background: #F0F4F8;
            border: 1px solid #D8E2EC;
            border-left: 4px solid {NAVY};
            border-radius: 7px;
            padding: 0.78rem 1.05rem;
            margin-bottom: 0.85rem;
        }}
        .insight-tag {{
            display: inline-block;
            font-size: 0.72rem;
            font-weight: 800;
            letter-spacing: 0.02em;
            color: {NAVY};
            background: #DCE7F3;
            padding: 0.12rem 0.48rem;
            border-radius: 4px;
            margin-bottom: 0.28rem;
        }}
        .insight-headline {{
            font-size: 1.03rem;
            font-weight: 800;
            color: {SLATE_DARK};
            line-height: 1.42;
            margin: 0;
        }}
        .insight-body {{
            font-size: 0.85rem;
            color: {SLATE_TEXT};
            line-height: 1.48;
            margin-top: 0.22rem;
            font-variant-numeric: tabular-nums;
        }}

        .warning-banner {{
            background: #FFFBEB;
            border: 1px solid #FDE68A;
            border-left: 4px solid {FREE_AMBER};
            border-radius: 7px;
            padding: 0.62rem 0.95rem;
            margin-bottom: 0.8rem;
            color: #78350F;
            font-size: 0.84rem;
            line-height: 1.45;
        }}
        .warning-banner strong {{
            color: #78350F;
        }}

        /* Editorial Summary / Takeaway Cards */
        .editorial-card {{
            background: {BG_CARD};
            border: 1px solid {BORDER_LIGHT};
            border-radius: 8px;
            padding: 1.0rem 1.1rem;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
            height: 100%;
        }}
        .editorial-card-badge {{
            font-size: 0.74rem;
            font-weight: 800;
            letter-spacing: 0.01em;
            margin-bottom: 0.26rem;
        }}
        .editorial-card-title {{
            font-size: 0.96rem;
            font-weight: 800;
            color: {SLATE_DARK};
            margin-bottom: 0.45rem;
            line-height: 1.35;
        }}
        .editorial-card-body {{
            font-size: 0.85rem;
            color: {SLATE_TEXT};
            line-height: 1.56;
            font-variant-numeric: tabular-nums;
        }}
        .editorial-card ul {{
            margin: 0.35rem 0 0.2rem 1.08rem;
            padding: 0;
        }}
        .editorial-card li {{
            margin-bottom: 0.34rem;
        }}

        /* Stacked full-width rank pills inside Tab 2 Right Card (zero mid-word wrap) */
        .rank-section {{
            margin-top: 0.5rem;
        }}
        .rank-col-title {{
            font-size: 0.78rem;
            font-weight: 800;
            margin-bottom: 0.24rem;
        }}
        .rank-item {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 0.5rem;
            padding: 0.28rem 0.58rem;
            border-radius: 5px;
            font-size: 0.82rem;
            margin-bottom: 0.24rem;
            white-space: nowrap;
            font-variant-numeric: tabular-nums;
        }}
        .rank-item.high {{
            background: #FFF7ED;
            border: 1px solid #FED7AA;
            color: #9A3412;
        }}
        .rank-item.low {{
            background: #F0FDFA;
            border: 1px solid #99F6E4;
            color: #115E59;
        }}

        /* Crisp full-width HTML comparison table below Chart 5 (zero truncation) */
        .reg-comp-table {{
            width: 100%;
            border-collapse: collapse;
            background: {BG_CARD};
            border: 1px solid {BORDER_LIGHT};
            border-radius: 7px;
            overflow: hidden;
            font-size: 0.82rem;
            margin-top: 0.2rem;
            margin-bottom: 0.45rem;
            font-variant-numeric: tabular-nums;
        }}
        .reg-comp-table th {{
            background: #F1F5F9;
            color: {NAVY};
            font-weight: 800;
            text-align: left;
            padding: 0.45rem 0.6rem;
            border-bottom: 1px solid {BORDER_LIGHT};
            white-space: nowrap;
        }}
        .reg-comp-table td {{
            padding: 0.45rem 0.6rem;
            color: {SLATE_DARK};
            border-bottom: 1px solid {GRID_LIGHT};
        }}
        .reg-comp-table tr:last-child td {{
            border-bottom: none;
            background: #F8FAFC;
        }}

        /* Sidebar compact summary box */
        .sidebar-summary {{
            background: #F8FAFC;
            border: 1px solid {BORDER_LIGHT};
            border-radius: 7px;
            padding: 0.68rem 0.82rem;
            font-size: 0.82rem;
            color: {SLATE_TEXT};
            line-height: 1.5;
            margin-bottom: 0.55rem;
            font-variant-numeric: tabular-nums;
        }}

        /* Compact 2-row regression summary box */
        .reg-note-box {{
            background: {BG_CARD};
            border: 1px solid {BORDER_LIGHT};
            border-left: 3px solid {NAVY};
            border-radius: 7px;
            padding: 0.75rem 0.95rem;
            margin-top: 0.45rem;
            font-size: 0.83rem;
            color: {SLATE_TEXT};
            line-height: 1.55;
            font-variant-numeric: tabular-nums;
        }}
        .reg-note-box ul {{
            margin: 0.25rem 0 0 1.05rem;
            padding: 0;
        }}
        .reg-note-box li {{
            margin-bottom: 0.25rem;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# 3. Editorial UI Component Renderers
# ---------------------------------------------------------------------------
def render_masthead(
    year_label: str,
    station_count: int,
    total_seoul_stations: int = 258,
) -> None:
    """Render the streamlined light editorial masthead with 4px Seoul Metro ribbon."""
    st.markdown(
        f"""
        <div class="editorial-masthead">
            <div class="metro-ribbon"></div>
            <div class="masthead-body">
                <div>
                    <div class="masthead-eyebrow">
                        서울시 교통정책과 · 서울교통공사 정책 브리핑
                    </div>
                    <h1 class="masthead-title">서울 지하철 무임승차, 언제·어디에 몰리고 어떻게 풀까?</h1>
                    <div class="masthead-subtitle">
                        공공데이터 4종(2024.01~2026.06 · 396만 행) 기반 실증 분석
                    </div>
                </div>
                <div class="masthead-badges">
                    <span class="meta-badge target">기준: {html.escape(year_label)}</span>
                    <span class="meta-badge">서울 25개 구 · {station_count:,} / {total_seoul_stations:,}역</span>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(
    label: str,
    value: str,
    accent_color: str,
    subtext: str = "",
) -> None:
    """Render a clean tabular-nums KPI card with a 3px semantic top accent."""
    sub_html = (
        f'<div class="kpi-subtext">{html.escape(subtext)}</div>' if subtext else ""
    )
    st.markdown(
        f"""
        <div class="kpi-card" style="border-top-color:{accent_color};">
            <div class="kpi-label">{html.escape(label)}</div>
            <div class="kpi-value">{html.escape(value)}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_insight_banner(
    headline: str,
    tag: str = "핵심 발견",
    body: str = "",
) -> None:
    """Render a crisp 1-line plain-Korean insight banner pinned at each tab top."""
    body_html = f'<div class="insight-body">{html.escape(body)}</div>' if body else ""
    st.markdown(
        f"""
        <div class="insight-banner">
            <div class="insight-tag">{html.escape(tag)}</div>
            <div class="insight-headline">{html.escape(headline)}</div>
            {body_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_warning_banner(title: str, body: str) -> None:
    """Render a concise 1-line warm-ivory warning banner."""
    st.markdown(
        f"""
        <div class="warning-banner">
            <strong>⚠ {html.escape(title)}</strong> — {html.escape(body)}
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# 4. Week 10 5-Point Plotly Polish Utility (Enforced on EVERY Chart)
# ---------------------------------------------------------------------------
def polish_fig(
    fig: go.Figure,
    title: str | None = None,
    subtitle: str | None = None,
    xaxis_title: str | None = None,
    yaxis_title: str | None = None,
    height: int = 410,
    hovermode: str = "closest",
    y_zero: bool = False,
    x_zero: bool = False,
    show_legend: bool = True,
    legend_bottom: bool = False,
    margin: dict[str, int] | None = None,
) -> go.Figure:
    """Apply consistent Week 10 5-point visual polish to every Plotly figure."""
    title_dict: dict[str, Any] | None = None
    if title:
        title_html = f"<b>{title}</b>"
        if subtitle:
            title_html += (
                f"<br><span style='font-size:12px;color:{SLATE_MUTED};font-weight:400;'>"
                f"{subtitle}</span>"
            )
        title_dict = dict(
            text=title_html,
            x=0.01,
            xanchor="left",
            xref="container",
            y=1.0,
            yanchor="top",
            yref="container",
            pad=dict(t=14),
            font=dict(size=14.5, color=SLATE_DARK, family=FONT_STACK),
        )

    extra_sub_lines = subtitle.count("<br>") if subtitle else 0
    default_margin = dict(
        l=56,
        r=22,
        t=(82 + 18 * extra_sub_lines) if subtitle else (58 if title else 28),
        b=98 if legend_bottom else 50,
    )
    if margin:
        default_margin.update(margin)

    legend_cfg = (
        dict(
            orientation="h",
            yref="container",
            yanchor="bottom",
            y=0.01,
            xanchor="left",
            x=0.01,
            bgcolor="rgba(255,255,255,0.0)",
            font=dict(size=11.5, color=SLATE_TEXT),
            title_text="",
        )
        if legend_bottom
        else dict(
            orientation="h",
            yanchor="bottom",
            y=1.01,
            xanchor="right",
            x=1.0,
            bgcolor="rgba(255,255,255,0.85)",
            font=dict(size=11.5, color=SLATE_TEXT),
            title_text="",
        )
    )

    layout_kwargs: dict[str, Any] = dict(
        height=height,
        paper_bgcolor=BG_CARD,
        plot_bgcolor=BG_CARD,
        font=dict(family=FONT_STACK, size=12, color=SLATE_TEXT),
        hovermode=hovermode,
        hoverlabel=dict(
            bgcolor="#FFFFFF",
            bordercolor=BORDER_LIGHT,
            font=dict(family=FONT_STACK, size=12, color=SLATE_DARK),
        ),
        showlegend=show_legend,
        legend=legend_cfg,
        margin=default_margin,
    )
    if title_dict is not None:
        layout_kwargs["title"] = title_dict

    fig.update_layout(**layout_kwargs)

    fig.update_xaxes(
        showgrid=True,
        gridcolor=GRID_LIGHT,
        zeroline=x_zero,
        zerolinecolor=SLATE_FAINT,
        linecolor=BORDER_LIGHT,
        tickfont=dict(size=11, color=SLATE_MUTED),
        title_font=dict(size=12, color=SLATE_DARK),
        automargin=True,
    )
    fig.update_yaxes(
        showgrid=True,
        gridcolor=GRID_LIGHT,
        zeroline=y_zero,
        zerolinecolor=SLATE_FAINT,
        linecolor=BORDER_LIGHT,
        tickfont=dict(size=11, color=SLATE_MUTED),
        title_font=dict(size=12, color=SLATE_DARK),
        automargin=True,
    )

    if xaxis_title is not None:
        fig.update_xaxes(title_text=xaxis_title)
    if yaxis_title is not None:
        fig.update_yaxes(title_text=yaxis_title)
    if y_zero:
        fig.update_yaxes(rangemode="tozero")
    if x_zero:
        fig.update_xaxes(rangemode="tozero")

    return fig
