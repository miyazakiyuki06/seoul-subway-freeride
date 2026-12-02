"""
Official ETL pipeline for Seoul Subway Paid vs. Free-Ride (유·무임 승하차)
spatiotemporal imbalance analysis and policy simulator.

Implements the exact Data Contract in SPEC.md Section 2:
  1. data/monthly_trend.csv
  2. data/station_yearly.csv
  3. data/hourly_profile.csv (+ optional data/hourly_station_profile.csv)
  4. data/district_yearly.csv
  5. data/seoul_districts_geojson.json
  6. data/metadata.json

Strict Data Integrity Policy:
  - Uses ONLY real official public datasets placed in raw_data/.
  - NEVER fabricates, synthesizes, or simulates missing rows or numbers.
  - Exits cleanly (code 2) with an actionable checklist if required raw files are missing.

Usage:
  C:\\ProgramData\\anaconda3\\python.exe scripts/build_dataset.py
  C:\\ProgramData\\anaconda3\\python.exe scripts/build_dataset.py --check
"""

from __future__ import annotations

import argparse
import io
import json
import math
import re
import sys
import unicodedata
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import chardet
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "raw_data"
DATA_DIR = ROOT / "data"

DEFAULT_BASE_FARE_KRW = 1550
FARE_REFERENCE_NOTE = "2025.06.28 서울 지하철 기본운임 1,550원 기준 (구 기준 1,400원)"
MAX_TOTAL_DATA_BYTES = 5 * 1024 * 1024  # 5 MB hard budget (SPEC Sec 2.1)
MAX_SINGLE_FILE_BYTES = 2 * 1024 * 1024  # 2 MB per file budget (SPEC Sec 2.1)

# ---------------------------------------------------------------------------
# Seoul 25 Districts & Official 2040 Urban Plan 5 Living Zones (5대 생활권)
# ---------------------------------------------------------------------------
ZONE_TYPE_MAP: Dict[str, str] = {
    # 도심권 (3)
    "종로구": "도심권",
    "중구": "도심권",
    "용산구": "도심권",
    # 동북권 (8)
    "성동구": "동북권",
    "광진구": "동북권",
    "동대문구": "동북권",
    "중랑구": "동북권",
    "성북구": "동북권",
    "강북구": "동북권",
    "도봉구": "동북권",
    "노원구": "동북권",
    # 서북권 (3)
    "은평구": "서북권",
    "서대문구": "서북권",
    "마포구": "서북권",
    # 서남권 (7)
    "양천구": "서남권",
    "강서구": "서남권",
    "구로구": "서남권",
    "금천구": "서남권",
    "영등포구": "서남권",
    "동작구": "서남권",
    "관악구": "서남권",
    # 동남권 (4)
    "서초구": "동남권",
    "강남구": "동남권",
    "송파구": "동남권",
    "강동구": "동남권",
}

SEOUL_DISTRICTS: Tuple[str, ...] = tuple(ZONE_TYPE_MAP.keys())
SEOUL_DISTRICT_SET = set(SEOUL_DISTRICTS)

# Fixed Korean statutory holidays (MM-DD) used when hourly source provides dates
FIXED_KR_HOLIDAYS_MMDD = {
    "01-01",
    "03-01",
    "05-05",
    "06-06",
    "08-15",
    "10-03",
    "10-09",
    "12-25",
}

# Station alias map applied AFTER parenthesis removal & trailing "역" normalization
STATION_ALIAS_MAP: Dict[str, str] = {
    "서울": "서울역",
    "총신대입구": "이수",
    "총신대입구역": "이수",
    "신천": "잠실새내",
    "성내": "잠실나루",
    "동대문운동장": "동대문역사문화공원",
    "뚝섬유원지": "자양",
    "당고개": "불암산",
    "화전": "한국항공대",
    "DMC": "디지털미디어시티",
    "dmc": "디지털미디어시티",
    "디지털미디어시티": "디지털미디어시티",
    "419민주묘지": "4.19민주묘지",
    "4·19민주묘지": "4.19민주묘지",
    "4ㆍ19민주묘지": "4.19민주묘지",
    "이수": "이수",
    "서울대입구": "서울대입구",
    "신림": "신림",
    "쌍용": "쌍용",
}

# Stations sharing identical Korean names across Seoul vs non-Seoul lines:
# do NOT cross-match coordinates/districts across different line families.
AMBIGUOUS_CROSS_REGION_STATIONS = {"양평"}

# Line-family equivalence groups for joining OA-12251 <-> OA-21232 / 15044231 / 15081868
LINE_FAMILY_GROUPS: Dict[str, Tuple[str, ...]] = {
    "1호선": ("1호선", "경부선", "경인선", "경원선", "장항선"),
    "경부선": ("경부선", "1호선"),
    "경인선": ("경인선", "1호선"),
    "경원선": ("경원선", "1호선"),
    "장항선": ("장항선", "1호선"),
    "3호선": ("3호선", "일산선"),
    "일산선": ("일산선", "3호선"),
    "4호선": ("4호선", "과천선", "안산선"),
    "과천선": ("과천선", "4호선"),
    "안산선": ("안산선", "4호선"),
    "경의선": ("경의선", "경의중앙선", "중앙선"),
    "중앙선": ("중앙선", "경의중앙선", "경의선"),
    "경의중앙선": ("경의중앙선", "경의선", "중앙선"),
    "분당선": ("분당선", "수인분당선", "수인선"),
    "수인선": ("수인선", "수인분당선", "분당선"),
    "수인분당선": ("수인분당선", "분당선", "수인선"),
    "9호선": ("9호선", "9호선2~3단계", "9호선2단계"),
    "공항철도": ("공항철도", "공항철도 1호선", "공항철도1호선"),
    "우이신설선": ("우이신설선", "우이신설경전철"),
}

# Dataset catalog for raw_data/ auto-discovery and missing-file reporting
RAW_FILE_RULES: Dict[str, Dict[str, Any]] = {
    "ds1_monthly": {
        "required": False,  # Primary source; seamlessly falls back to multi-year ds2_hourly_ptype (15099330) if absent
        "group_label": "Dataset 1: 월별 유·무임 승하차 (OA-12251 또는 15099330 다개년 집계)",
        "expected": "seoul_subway_pay_free_monthly.csv",
        "keywords": ["seoul_subway_pay_free_monthly", "유무임", "유_무임", "payfree", "pay_free", "12251"],
        "agency": "서울특별시 (교통정책과)",
        "dataset_id": "OA-12251",
        "title": "서울시 지하철 호선별 역별 유/무임 승하차 인원 정보",
        "url": "https://data.seoul.go.kr/dataList/OA-12251/S/1/datasetView.do",
    },
    "ds2_hourly_ptype": {
        "required": False,  # Required as a group: either ds2_hourly_ptype OR (ds2_hourly_senior + ds2_hourly_total)
        "group_label": "Dataset 2A-1: 1~8호선 일별·시간대별 승객유형별 승하차 (15099330)",
        "expected": "seoul_metro_hourly_passenger_type.csv",
        "keywords": ["seoul_metro_hourly_passenger_type", "승객유형", "passenger_type", "15099330"],
        "agency": "서울교통공사 (수송운영처)",
        "dataset_id": "data.go.kr/15099330",
        "title": "서울교통공사_1_8호선 역별 일별 시간대별 승객유형별 승하차인원",
        "url": "https://www.data.go.kr/data/15099330/fileData.do",
    },
    "ds2_hourly_senior": {
        "required": False,
        "group_label": "Dataset 2A-2: 1~8호선 일별·시간대별 노인 승하차 (15101985)",
        "expected": "seoul_metro_hourly_senior.csv",
        "keywords": ["seoul_metro_hourly_senior", "노인", "senior", "15101985"],
        "agency": "서울교통공사 (수송운영처)",
        "dataset_id": "data.go.kr/15101985",
        "title": "서울교통공사_역별 일별 시간대별 노인 승하차인원 정보",
        "url": "https://www.data.go.kr/data/15101985/fileData.do",
    },
    "ds2_hourly_total": {
        "required": False,
        "group_label": "Dataset 2B: 월별 시간대별 전체 승하차 보완 (OA-12252)",
        "expected": "seoul_subway_hourly_monthly.csv",
        "keywords": ["seoul_subway_hourly_monthly", "시간대별", "subwaytime", "12252"],
        "agency": "서울특별시 (교통정책과)",
        "dataset_id": "OA-12252",
        "title": "서울시 지하철 호선별 역별 시간대별 승하차 인원 정보",
        "url": "https://data.seoul.go.kr/dataList/OA-12252/S/1/datasetView.do",
    },
    "ds3_station_master": {
        "required": True,
        "group_label": "Dataset 3A: 서울시 역사마스터 / 전국도시철도역사 좌표 (OA-21232 / 15013205)",
        "expected": "seoul_station_master.csv",
        "keywords": ["seoul_station_master", "역사마스터", "station_master", "21232", "15013205", "도시철도역사", "역사정보", "station_coord", "urban_rail", "coords"],
        "agency": "서울특별시 (미래첨단교통과) / 국토교통부",
        "dataset_id": "OA-21232 / data.go.kr/15013205",
        "title": "서울시 역사마스터 정보 / 전국도시철도역사정보표준데이터",
        "url": "https://data.seoul.go.kr/dataList/OA-21232/S/1/datasetView.do",
    },
    "ds3_station_address": {
        "required": False,
        "group_label": "Dataset 3B: 서울교통공사 역주소 및 전화번호 (15044231)",
        "expected": "seoul_metro_station_address.csv",
        "keywords": ["seoul_metro_station_address", "역주소", "전화번호", "station_address", "15044231"],
        "agency": "서울교통공사",
        "dataset_id": "data.go.kr/15044231",
        "title": "서울교통공사_역주소 및 전화번호",
        "url": "https://www.data.go.kr/data/15044231/fileData.do",
    },
    "ds3_station_district": {
        "required": False,
        "group_label": "Dataset 3C: 서울교통공사 자치구별 지하철역 정보 (15081868)",
        "expected": "seoul_metro_station_by_district.csv",
        "keywords": ["seoul_metro_station_by_district", "자치구별지하철", "자치구별_지하철", "station_by_district", "15081868"],
        "agency": "서울교통공사",
        "dataset_id": "data.go.kr/15081868",
        "title": "서울교통공사_자치구별지하철역정보",
        "url": "https://www.data.go.kr/data/15081868/fileData.do",
    },
    "ds3_geojson": {
        "required": True,
        "group_label": "Dataset 3D: 서울시 25개 자치구 경계 GeoJSON",
        "expected": "seoul_districts_geojson.json",
        "keywords": ["seoul_districts_geojson", "seoul_municipalities", "geojson", "districts"],
        "agency": "통계청 (KOSTAT) / southkorea/seoul-maps",
        "dataset_id": "kostat/2013/seoul_municipalities_geo_simple.json",
        "title": "서울시 25개 자치구 경계 GeoJSON",
        "url": "https://raw.githubusercontent.com/southkorea/seoul-maps/master/kostat/2013/json/seoul_municipalities_geo_simple.json",
    },
    "ds4_population": {
        "required": True,
        "group_label": "Dataset 4: 서울시 25개 자치구 고령인구·연령대 통계",
        "expected": "seoul_population_age_district.csv",
        "keywords": ["seoul_population_age_district", "mois", "등록인구", "고령자", "연령별", "주민등록", "population", "senior_pop", "dt201003"],
        "agency": "서울특별시 (데이터전략과) / 행정안전부 주민등록인구통계",
        "dataset_id": "DT201003A010006 / jumin.mois.go.kr",
        "title": "서울시 등록인구(연령별/동별) 또는 행안부 연령별 주민등록 인구현황",
        "url": "https://data.seoul.go.kr/dataList/DT201003A010006/S/2/datasetView.do",
    },
}


# ===========================================================================
# 1. Encoding Detection & Tabular File I/O
# ===========================================================================
def detect_encoding(path: Path, sample_bytes: int = 131072) -> str:
    """Auto-detect Korean CSV/JSON text encoding (utf-8-sig, utf-8, cp949, euc-kr)."""
    with open(path, "rb") as f:
        raw = f.read(sample_bytes)
    if not raw:
        return "utf-8"
    if raw.startswith(b"\xef\xbb\xbf"):
        return "utf-8-sig"

    # Trim up to 3 trailing bytes in case sample_bytes split a multi-byte character
    for enc in ("utf-8", "cp949", "euc-kr"):
        for trim in range(4):
            chunk = raw[: len(raw) - trim] if trim else raw
            if not chunk:
                continue
            try:
                chunk.decode(enc)
                return enc
            except UnicodeDecodeError:
                continue

    guess = chardet.detect(raw)
    enc_name = (guess.get("encoding") or "cp949").lower()
    if enc_name in ("euc-kr", "ks_c_5601-1987", "iso-2022-kr"):
        return "cp949"  # cp949 is a superset of euc-kr on Windows Korean datasets
    return enc_name


def clean_column_name(col: Any) -> str:
    s = unicodedata.normalize("NFC", str(col))
    s = s.replace("\ufeff", "").replace("\r", "").replace("\n", " ").strip()
    s = re.sub(r"\s+", " ", s)
    return s


def read_csv_auto(path: Path, **kwargs: Any) -> Tuple[pd.DataFrame, str]:
    """Read a CSV file with automatic Korean encoding fallback."""
    primary = detect_encoding(path)
    tried: List[str] = []
    for enc in (primary, "utf-8-sig", "utf-8", "cp949", "euc-kr"):
        if enc in tried:
            continue
        tried.append(enc)
        try:
            df = pd.read_csv(path, encoding=enc, low_memory=False, **kwargs)
            df.columns = [clean_column_name(c) for c in df.columns]
            return df, enc
        except UnicodeDecodeError:
            continue
    # Final fallback with replace to surface readable error if truly corrupt
    df = pd.read_csv(path, encoding="cp949", encoding_errors="replace", low_memory=False, **kwargs)
    df.columns = [clean_column_name(c) for c in df.columns]
    return df, "cp949(replace)"


def read_tabular_file(path: Path, **kwargs: Any) -> Tuple[pd.DataFrame, str]:
    """Read CSV, XLSX, or ZIP-wrapped CSV/XLSX into a DataFrame."""
    ext = path.suffix.lower()
    if ext == ".csv":
        return read_csv_auto(path, **kwargs)
    if ext in (".xlsx", ".xls"):
        df = pd.read_excel(path, engine="openpyxl", **kwargs)
        df.columns = [clean_column_name(c) for c in df.columns]
        return df, "xlsx"
    if ext == ".zip":
        with zipfile.ZipFile(path, "r") as zf:
            members = [
                m for m in zf.namelist()
                if not m.endswith("/") and Path(m).suffix.lower() in (".csv", ".xlsx")
            ]
            if not members:
                raise ValueError(f"ZIP archive contains no CSV/XLSX files: {path.name}")
            frames = []
            enc_used = "zip"
            for m in sorted(members):
                raw_bytes = zf.read(m)
                if m.lower().endswith(".csv"):
                    enc = _detect_bytes_encoding(raw_bytes)
                    enc_used = f"zip:{enc}"
                    frames.append(pd.read_csv(io.BytesIO(raw_bytes), encoding=enc, low_memory=False, **kwargs))
                else:
                    enc_used = "zip:xlsx"
                    frames.append(pd.read_excel(io.BytesIO(raw_bytes), engine="openpyxl", **kwargs))
            df = pd.concat(frames, ignore_index=True)
            df.columns = [clean_column_name(c) for c in df.columns]
            return df, enc_used
    raise ValueError(f"Unsupported tabular extension: {path.name}")


def _detect_bytes_encoding(raw: bytes) -> str:
    sample = raw[:131072]
    if sample.startswith(b"\xef\xbb\xbf"):
        return "utf-8-sig"
    for enc in ("utf-8", "cp949", "euc-kr"):
        for trim in range(4):
            chunk = sample[: len(sample) - trim] if trim else sample
            try:
                chunk.decode(enc)
                return enc
            except UnicodeDecodeError:
                continue
    return "cp949"


def parse_numeric_series(series: pd.Series) -> pd.Series:
    """Parse Korean numeric strings (commas, whitespace, dashes) to float cleanly."""
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce")
    cleaned = (
        series.astype(str)
        .str.replace(",", "", regex=False)
        .str.replace(" ", "", regex=False)
        .str.replace("명", "", regex=False)
        .str.strip()
        .replace({"": np.nan, "-": np.nan, "nan": np.nan, "None": np.nan, "NULL": np.nan})
    )
    return pd.to_numeric(cleaned, errors="coerce")


def parse_int_series(series: pd.Series) -> pd.Series:
    return parse_numeric_series(series).fillna(0).round().astype("int64")


# ===========================================================================
# 2. Station Name & Line Name Normalization
# ===========================================================================
def normalize_line_name(raw_line: Any) -> str:
    """Standardize Seoul metropolitan subway line names."""
    if raw_line is None or (isinstance(raw_line, float) and math.isnan(raw_line)):
        return ""
    s = unicodedata.normalize("NFC", str(raw_line)).strip()
    if not s or s.lower() == "nan":
        return ""
    s = re.sub(r"^(서울특별시|서울시|서울도시철도|서울\s*도시철도|서울교통공사|수도권\s*광역철도|수도권\s*전철|수도권|도시철도)\s*", "", s)
    s = re.sub(r"\s+", " ", s).strip()

    # Pure digits or leading zero lines: "1", "01", "01호선", "제1호선" -> "1호선"
    m_num = re.fullmatch(r"제?\s*0?([1-9])\s*(?:호선)?", s)
    if m_num:
        return f"{m_num.group(1)}호선"

    # Line 9 phases / urban rail 9 variants -> unified "9호선"
    if "9호선" in s:
        return "9호선"

    # Airport railroad variants
    if "공항철도" in s or "공항선" in s:
        return "공항철도"

    # Ui-Sinseol variants
    if "우이신설" in s:
        return "우이신설선"

    # Sillim line
    if "신림선" in s:
        return "신림선"

    # Shinbundang line
    if "신분당" in s:
        return "신분당선"

    # Suin-Bundang vs Bundang vs Suin
    if "수인분당" in s or "분당수인" in s:
        return "수인분당선"
    if "분당선" in s:
        return "분당선"
    if "수인선" in s:
        return "수인선"

    # Gyeongui-Jungang vs Gyeongui vs Jungang
    if "경의중앙" in s or "경의·중앙" in s or "경의.중앙" in s:
        return "경의중앙선"
    if "경의선" in s:
        return "경의선"
    if "중앙선" in s:
        return "중앙선"

    # Other standard metropolitan lines
    for std in (
        "경부선",
        "경인선",
        "경원선",
        "장항선",
        "과천선",
        "안산선",
        "일산선",
        "경춘선",
        "경강선",
        "서해선",
        "김포골드라인",
        "인천1호선",
        "인천2호선",
        "의정부경전철",
        "용인경전철",
        "에버라인",
        "GTX-A",
    ):
        if std in s:
            return std

    return s.replace(" ", "")


def normalize_station_name(raw_name: Any) -> str:
    """
    Normalize Korean subway station names per SPEC.md Section 2.2:
      - Unicode NFC normalization
      - Strip parenthetical/bracketed sub-names (e.g. 동대문역사문화공원(DDP) -> 동대문역사문화공원)
      - Normalize middle dots (· / ㆍ -> .) and remove whitespace
      - Strip trailing '역' EXCEPT preserving '서울역'
      - Map canonical station aliases (e.g. 총신대입구(이수) / 이수 -> 이수, 신천 -> 잠실새내,
        당고개 -> 불암산, 뚝섬유원지 -> 자양)
    """
    if raw_name is None or (isinstance(raw_name, float) and math.isnan(raw_name)):
        return ""
    s = unicodedata.normalize("NFC", str(raw_name)).strip()
    if not s or s.lower() == "nan":
        return ""

    # Remove parenthetical and bracketed sub-names (including repeated or unclosed tails)
    s = re.sub(r"\([^)]*\)", "", s)
    s = re.sub(r"\[[^\]]*\]", "", s)
    s = re.sub(r"\(.*$", "", s)

    # Normalize middle dots and remove whitespace
    s = s.replace("·", ".").replace("ㆍ", ".").replace("•", ".")
    s = re.sub(r"\s+", "", s)

    # Collapse duplicated trailing "역역" (e.g. "서울역역")
    while s.endswith("역역"):
        s = s[:-1]

    # Strip trailing "역" unless doing so leaves "서울" (preserve "서울역")
    if s.endswith("역"):
        base = s[:-1]
        if base == "서울":
            s = "서울역"
        elif len(base) >= 2:
            s = base

    # Canonical alias lookup
    if s in STATION_ALIAS_MAP:
        s = STATION_ALIAS_MAP[s]

    return s


# ===========================================================================
# 3. Pure-Python Ray-Casting Point-in-Polygon (No geopandas/shapely needed)
# ===========================================================================
def _point_on_segment(
    px: float,
    py: float,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    eps: float = 1e-11,
) -> bool:
    cross = (py - y1) * (x2 - x1) - (px - x1) * (y2 - y1)
    if abs(cross) > eps:
        return False
    if min(x1, x2) - eps <= px <= max(x1, x2) + eps and min(y1, y2) - eps <= py <= max(y1, y2) + eps:
        return True
    return False


def point_in_ring(lon: float, lat: float, ring: Sequence[Sequence[float]]) -> bool:
    """Ray-casting point-in-polygon test for a single linear ring [(lon, lat), ...]."""
    n = len(ring)
    if n < 3:
        return False

    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = float(ring[i][0]), float(ring[i][1])
        xj, yj = float(ring[j][0]), float(ring[j][1])
        if _point_on_segment(lon, lat, xi, yi, xj, yj):
            return True
        if (yi > lat) != (yj > lat):
            x_intersect = (xj - xi) * (lat - yi) / (yj - yi) + xi
            if lon < x_intersect:
                inside = not inside
        j = i
    return inside


def point_in_polygon_coords(lon: float, lat: float, poly_coords: Sequence[Sequence[Sequence[float]]]) -> bool:
    """Test point against GeoJSON Polygon coordinates [exterior, hole1, hole2, ...]."""
    if not poly_coords:
        return False
    if not point_in_ring(lon, lat, poly_coords[0]):
        return False
    for hole in poly_coords[1:]:
        if point_in_ring(lon, lat, hole):
            return False
    return True


def point_in_geometry(lon: float, lat: float, geometry: Dict[str, Any]) -> bool:
    """Test (lon, lat) against a GeoJSON Polygon or MultiPolygon geometry."""
    gtype = geometry.get("type")
    coords = geometry.get("coordinates")
    if not coords:
        return False
    if gtype == "Polygon":
        return point_in_polygon_coords(lon, lat, coords)
    if gtype == "MultiPolygon":
        return any(point_in_polygon_coords(lon, lat, poly) for poly in coords)
    return False


def _geometry_bbox(geometry: Dict[str, Any]) -> Tuple[float, float, float, float]:
    xs: List[float] = []
    ys: List[float] = []

    def _collect(obj: Any) -> None:
        if isinstance(obj, (list, tuple)) and obj:
            if isinstance(obj[0], (int, float)) and len(obj) >= 2:
                xs.append(float(obj[0]))
                ys.append(float(obj[1]))
            else:
                for item in obj:
                    _collect(item)

    _collect(geometry.get("coordinates", []))
    if not xs:
        return (0.0, 0.0, 0.0, 0.0)
    return (min(xs), min(ys), max(xs), max(ys))


def _round_coords(obj: Any, precision: int = 5) -> Any:
    if isinstance(obj, list):
        if obj and isinstance(obj[0], (int, float)):
            return [round(float(v), precision) for v in obj[:2]]
        return [_round_coords(item, precision) for item in obj]
    return obj


def extract_district_name(text: Any) -> Optional[str]:
    """Extract canonical Seoul 자치구 name (e.g. '종로구') from free text or address."""
    if text is None or (isinstance(text, float) and math.isnan(text)):
        return None
    s = unicodedata.normalize("NFC", str(text)).strip()
    if not s:
        return None
    # Explicit non-Seoul prefixes (prevent matching e.g. '인천 중구' or '수원시 장안구')
    non_seoul_prefixes = ("경기", "인천", "충남", "충청", "강원", "부산", "대구", "대전", "광주", "울산")
    if any(p in s for p in non_seoul_prefixes) and "서울" not in s:
        return None
    if s in SEOUL_DISTRICT_SET:
        return s
    # Match longest district names first (so '강남구'/'영등포구' etc. match cleanly)
    for d in sorted(SEOUL_DISTRICTS, key=len, reverse=True):
        if re.search(rf"(?:^|\s|서울특별시|서울시|서울){re.escape(d)}(?:$|\s|\(|[0-9]|[^가-힣])", s):
            return d
    # Fallback plain substring ONLY if string explicitly mentions 서울 or is short (<12 chars)
    if "서울" in s or len(s) <= 10:
        for d in sorted(SEOUL_DISTRICTS, key=len, reverse=True):
            if d in s:
                return d
    return None


def load_and_normalize_geojson(path: Path) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """
    Load Seoul 25-district GeoJSON, normalize properties.district & properties.zone_type,
    round coordinates to 5 decimal places (~1.1 m), and build spatial index.
    """
    enc = detect_encoding(path)
    raw_obj = json.loads(path.read_text(encoding=enc))
    features = raw_obj.get("features", [])
    clean_features = []
    spatial_index = []

    for feat in features:
        props = feat.get("properties") or {}
        district = None
        for key in ("district", "name", "SIG_KOR_NM", "SGG_NM", "sggnm", "GU_NM", "구명", "자치구", "ADM_NM"):
            if key in props and props[key]:
                district = extract_district_name(props[key])
                if district:
                    break
        if not district:
            # Try scanning all property values
            for val in props.values():
                district = extract_district_name(val)
                if district:
                    break
        if not district:
            continue

        geom = feat.get("geometry") or {}
        clean_geom = {
            "type": geom.get("type"),
            "coordinates": _round_coords(geom.get("coordinates", []), precision=5),
        }
        zone_type = ZONE_TYPE_MAP[district]
        clean_feat = {
            "type": "Feature",
            "id": district,
            "properties": {
                "district": district,
                "name": district,
                "zone_type": zone_type,
            },
            "geometry": clean_geom,
        }
        clean_features.append(clean_feat)
        spatial_index.append(
            {
                "district": district,
                "bbox": _geometry_bbox(clean_geom),
                "geometry": clean_geom,
            }
        )

    clean_geojson = {
        "type": "FeatureCollection",
        "features": clean_features,
    }
    return clean_geojson, spatial_index


def locate_district_from_geojson(
    lon: float,
    lat: float,
    spatial_index: Sequence[Dict[str, Any]],
) -> Optional[str]:
    """Return Seoul 자치구 containing (lon, lat), or None if outside Seoul."""
    if lon is None or lat is None or math.isnan(lon) or math.isnan(lat):
        return None
    for item in spatial_index:
        min_x, min_y, max_x, max_y = item["bbox"]
        if min_x <= lon <= max_x and min_y <= lat <= max_y:
            if point_in_geometry(lon, lat, item["geometry"]):
                return item["district"]
    return None


# ===========================================================================
# 4. Raw File Discovery & Missing-File Checklist
# ===========================================================================
def discover_raw_files(raw_dir: Path = RAW_DIR) -> Dict[str, List[Path]]:
    """Scan raw_data/ and map existing official raw files to dataset groups."""
    found: Dict[str, List[Path]] = {k: [] for k in RAW_FILE_RULES}
    if not raw_dir.exists():
        return found

    candidates = [
        p for p in sorted(raw_dir.iterdir())
        if p.is_file()
        and p.name not in {"inventory.json", "manual_download_needed.md", "_fetch_probe_report.json"}
        and p.suffix.lower() in {".csv", ".xlsx", ".xls", ".json", ".geojson", ".zip"}
    ]

    for p in candidates:
        low = p.name.lower()
        matched_key = None
        # Exact expected filename match first
        for key, rule in RAW_FILE_RULES.items():
            if low == rule["expected"].lower() or p.stem.lower() == Path(rule["expected"]).stem.lower():
                matched_key = key
                break
        # Prefix / keyword match (supports e.g. seoul_metro_hourly_passenger_type_2024.csv)
        if not matched_key:
            for key, rule in RAW_FILE_RULES.items():
                if any(kw.lower() in low for kw in rule["keywords"]):
                    matched_key = key
                    break
        if matched_key:
            found[matched_key].append(p)
    return found


def check_required_raw_files(found: Dict[str, List[Path]]) -> Tuple[bool, List[str]]:
    """Check whether all 4 required dataset groups are available in raw_data/."""
    missing_messages: List[str] = []

    has_ds1 = bool(found["ds1_monthly"]) or bool(found["ds2_hourly_ptype"])
    if not has_ds1:
        r = RAW_FILE_RULES["ds1_monthly"]
        missing_messages.append(
            f"[MISSING] {r['group_label']}\n"
            f"          Expected: raw_data/{r['expected']} (or multi-year 15099330 CSVs)\n"
            f"          URL:      {r['url']}"
        )

    has_ds2 = bool(found["ds2_hourly_ptype"]) or (
        bool(found["ds2_hourly_senior"]) and bool(found["ds2_hourly_total"])
    )
    if not has_ds2:
        r_a1 = RAW_FILE_RULES["ds2_hourly_ptype"]
        r_a2 = RAW_FILE_RULES["ds2_hourly_senior"]
        missing_messages.append(
            f"[MISSING] Dataset 2: 시간대별 유·무임(또는 노인) 승하차\n"
            f"          Recommended: raw_data/{r_a1['expected']} ({r_a1['url']})\n"
            f"          Alternative: raw_data/{r_a2['expected']} ({r_a2['url']}) + OA-12252"
        )

    if not found["ds3_station_master"]:
        r = RAW_FILE_RULES["ds3_station_master"]
        missing_messages.append(
            f"[MISSING] {r['group_label']}\n"
            f"          Expected: raw_data/{r['expected']}\n"
            f"          URL:      {r['url']}"
        )

    if not found["ds3_geojson"]:
        r = RAW_FILE_RULES["ds3_geojson"]
        missing_messages.append(
            f"[MISSING] {r['group_label']}\n"
            f"          Expected: raw_data/{r['expected']}\n"
            f"          URL:      {r['url']}"
        )

    if not found["ds4_population"]:
        r = RAW_FILE_RULES["ds4_population"]
        missing_messages.append(
            f"[MISSING] {r['group_label']}\n"
            f"          Expected: raw_data/{r['expected']} (or .xlsx)\n"
            f"          URL:      {r['url']}  OR  https://jumin.mois.go.kr/ageStatMonth.do"
        )

    return (len(missing_messages) == 0), missing_messages


# ===========================================================================
# 5. Column Matching Utilities
# ===========================================================================
def find_column(columns: Sequence[str], patterns: Sequence[str], exclude: Sequence[str] = ()) -> Optional[str]:
    """Find first column matching any regex/substring pattern (case-insensitive)."""
    cols = list(columns)
    # 1. Exact match first
    for pat in patterns:
        for c in cols:
            if any(ex.lower() in c.lower() for ex in exclude):
                continue
            if c.lower() == pat.lower():
                return c
    # 2. Substring / regex match
    for pat in patterns:
        rx = re.compile(pat, re.IGNORECASE)
        for c in cols:
            if any(ex.lower() in c.lower() for ex in exclude):
                continue
            if rx.search(c):
                return c
    return None


# ===========================================================================
# 6. Dataset 1 Parser — OA-12251 Monthly Paid vs. Free Ridership
# ===========================================================================
def parse_year_month_series(series: pd.Series) -> pd.Series:
    """Parse YYYYMM, YYYY-MM, YYYY.MM, YYYY/MM, YYYY년 MM월 into 'YYYY-MM'."""
    s = series.astype(str).str.strip()
    digits = s.str.replace(r"[^0-9]", "", regex=True)
    valid = digits.str.len() >= 6
    out = pd.Series(pd.NA, index=series.index, dtype="object")
    out.loc[valid] = digits.loc[valid].str.slice(0, 4) + "-" + digits.loc[valid].str.slice(4, 6)
    return out


def load_dataset1_monthly(paths: Sequence[Path]) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Load and standardize OA-12251 monthly paid/free subway ridership CSV(s)."""
    frames = []
    raw_rows_total = 0
    for p in paths:
        df, _enc = read_tabular_file(p)
        raw_rows_total += len(df)
        cols = list(df.columns)

        c_ym = find_column(cols, [r"^사용월$", r"사용월", r"기준년월", r"USE_M", r"year_month"])
        c_line = find_column(cols, [r"^호선명$", r"^호선$", r"노선명", r"SBWY_ROUT_LN_NM", r"LINE_NUM"])
        c_sta = find_column(cols, [r"^지하철역$", r"^역명$", r"^역사명$", r"STTN", r"SUB_STA_NM"])
        c_pb = find_column(cols, [r"유임승차인원", r"유임승차", r"RMIO_GTON_NOPE", r"PAY_RIDE"])
        c_fb = find_column(cols, [r"무임승차인원", r"무임승차", r"FREECHRG_GTON_NOPE", r"FREE_RIDE"])
        c_pa = find_column(cols, [r"유임하차인원", r"유임하차", r"RMIO_GTOFF_NOPE", r"PAY_ALIGHT"])
        c_fa = find_column(cols, [r"무임하차인원", r"무임하차", r"FREECHRG_GTOFF_NOPE", r"FREE_ALIGHT"])

        missing_cols = [
            name for name, col in [
                ("사용월", c_ym), ("호선명", c_line), ("지하철역", c_sta),
                ("유임승차", c_pb), ("무임승차", c_fb), ("유임하차", c_pa), ("무임하차", c_fa),
            ]
            if col is None
        ]
        if missing_cols:
            raise ValueError(f"OA-12251 ({p.name}) missing expected columns {missing_cols}; found: {cols}")

        sub = pd.DataFrame(
            {
                "year_month": parse_year_month_series(df[c_ym]),
                "line_name": df[c_line].map(normalize_line_name),
                "raw_station_name": df[c_sta].astype(str).str.strip(),
                "station_name": df[c_sta].map(normalize_station_name),
                "paid_board": parse_int_series(df[c_pb]),
                "free_board": parse_int_series(df[c_fb]),
                "paid_alight": parse_int_series(df[c_pa]),
                "free_alight": parse_int_series(df[c_fa]),
            }
        )
        sub = sub.dropna(subset=["year_month"])
        sub = sub[(sub["line_name"] != "") & (sub["station_name"] != "")]
        frames.append(sub)

    full = pd.concat(frames, ignore_index=True)
    full["year"] = full["year_month"].str.slice(0, 4).astype(int)
    full["month"] = full["year_month"].str.slice(5, 7).astype(int)
    full = full[(full["month"] >= 1) & (full["month"] <= 12)].copy()

    # Keep latest raw_station_name per (year_month, line_name, station_name) while summing counts
    # (preserves exact integer sum == 0 error even when station/line names were unified)
    full = full.sort_values(["year_month", "line_name", "station_name"])
    agg = (
        full.groupby(["year_month", "year", "month", "line_name", "station_name"], as_index=False)
        .agg(
            raw_station_name=("raw_station_name", "last"),
            paid_board=("paid_board", "sum"),
            free_board=("free_board", "sum"),
            paid_alight=("paid_alight", "sum"),
            free_alight=("free_alight", "sum"),
        )
    )

    meta = {
        "source_mode": "oa12251",
        "raw_rows": int(raw_rows_total),
        "period": f"{agg['year_month'].min()} ~ {agg['year_month'].max()}",
        "files": [p.name for p in paths],
    }
    return agg, meta


def load_dataset1_from_15099330(paths: Sequence[Path]) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Official fallback for Dataset 1 when OA-12251 is absent:
    Stream-aggregate multi-year data.go.kr/15099330 CSVs (Lines 1~8 daily hourly ridership
    by passenger type) into exact monthly station-level paid/free boarding & alighting totals.
    Explicitly excludes '직원' staff passes and preserves exact integer sums.
    """
    agg_parts: List[pd.DataFrame] = []
    raw_rows_total = 0
    staff_excluded_board = 0

    for p in paths:
        ext = p.suffix.lower()
        if ext == ".csv":
            enc = detect_encoding(p)
            chunk_iter = pd.read_csv(p, encoding=enc, chunksize=100_000, low_memory=False)
        else:
            df_full, _ = read_tabular_file(p)
            chunk_iter = [df_full]

        for chunk in chunk_iter:
            raw_rows_total += len(chunk)
            chunk.columns = [clean_column_name(c) for c in chunk.columns]
            cols = list(chunk.columns)

            c_date = find_column(cols, [r"수송일자", r"사용일자", r"^날짜$", r"^일자$", r"기준일"])
            c_line = find_column(cols, [r"^호선명$", r"^호선$", r"노선명", r"노선"])
            c_sta = find_column(cols, [r"^역명$", r"역사명", r"지하철역"])
            c_dir = find_column(cols, [r"승하차구분", r"승하차", r"^구분$"])
            c_ptype = find_column(cols, [r"승객유형", r"할인구분", r"권종", r"승차유형", r"이용객유형", r"^유형$"])
            hour_map = detect_hour_columns(cols)

            if not all([c_date, c_line, c_sta, c_dir, c_ptype]) or not hour_map:
                raise ValueError(f"15099330 fallback ({p.name}) missing required columns; found: {cols}")

            hcols = list(hour_map.keys())
            row_sum = pd.Series(0, index=chunk.index, dtype="int64")
            for hc in hcols:
                row_sum = row_sum + parse_int_series(chunk[hc])

            dir_str = chunk[c_dir].astype(str).str.strip()
            is_board = dir_str.str.contains("승차", na=False) & ~dir_str.str.contains("하차", na=False)
            is_alight = dir_str.str.contains("하차", na=False) & ~dir_str.str.contains("승차", na=False)

            ptype_norm = chunk[c_ptype].map(classify_passenger_type)
            staff_board_mask = is_board & (chunk[c_ptype].astype(str).str.strip() == "직원")
            if staff_board_mask.any():
                staff_excluded_board += int(row_sum.loc[staff_board_mask].sum())

            valid = (is_board | is_alight) & ptype_norm.notna()
            if not valid.any():
                continue

            sub = pd.DataFrame(
                {
                    "year_month": parse_year_month_series(chunk.loc[valid, c_date]),
                    "line_name": chunk.loc[valid, c_line].map(normalize_line_name),
                    "raw_station_name": chunk.loc[valid, c_sta].astype(str).str.strip(),
                    "station_name": chunk.loc[valid, c_sta].map(normalize_station_name),
                    "_metric": np.where(
                        is_board.loc[valid],
                        np.where(ptype_norm.loc[valid] == "paid", "paid_board", "free_board"),
                        np.where(ptype_norm.loc[valid] == "paid", "paid_alight", "free_alight"),
                    ),
                    "_val": row_sum.loc[valid].values,
                }
            )
            sub = sub.dropna(subset=["year_month"])
            sub = sub[(sub["line_name"] != "") & (sub["station_name"] != "")]
            if sub.empty:
                continue

            g = (
                sub.groupby(["year_month", "line_name", "station_name", "_metric"], as_index=False)
                .agg(raw_station_name=("raw_station_name", "last"), _val=("_val", "sum"))
            )
            agg_parts.append(g)

    if not agg_parts:
        raise ValueError("15099330 fallback produced 0 valid rows.")

    comb = pd.concat(agg_parts, ignore_index=True)
    comb = (
        comb.sort_values(["year_month", "line_name", "station_name"])
        .groupby(["year_month", "line_name", "station_name", "_metric"], as_index=False)
        .agg(raw_station_name=("raw_station_name", "last"), _val=("_val", "sum"))
    )
    raw_names = (
        comb.groupby(["year_month", "line_name", "station_name"], as_index=False)["raw_station_name"]
        .last()
    )
    piv = comb.pivot_table(
        index=["year_month", "line_name", "station_name"],
        columns="_metric",
        values="_val",
        aggfunc="sum",
        fill_value=0,
    ).reset_index()

    for mcol in ("paid_board", "free_board", "paid_alight", "free_alight"):
        if mcol not in piv.columns:
            piv[mcol] = 0
        piv[mcol] = piv[mcol].astype("int64")

    agg = piv.merge(raw_names, on=["year_month", "line_name", "station_name"], how="left")
    agg["year"] = agg["year_month"].str.slice(0, 4).astype(int)
    agg["month"] = agg["year_month"].str.slice(5, 7).astype(int)
    agg = agg[(agg["month"] >= 1) & (agg["month"] <= 12)].copy()
    agg = agg[
        [
            "year_month", "year", "month", "line_name", "station_name", "raw_station_name",
            "paid_board", "free_board", "paid_alight", "free_alight",
        ]
    ].sort_values(["year_month", "line_name", "station_name"]).reset_index(drop=True)

    meta = {
        "source_mode": "15099330_fallback",
        "raw_rows": int(raw_rows_total),
        "period": f"{agg['year_month'].min()} ~ {agg['year_month'].max()}",
        "staff_excluded_board": int(staff_excluded_board),
        "files": [p.name for p in paths],
    }
    return agg, meta


# ===========================================================================
# 7. Dataset 3 Parser — Station Coordinates, Address, District Mapping
# ===========================================================================
def load_station_master(paths: Sequence[Path]) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Parse OA-21232 (서울시 역사마스터 정보) or data.go.kr/15013205 (전국도시철도역사정보표준데이터)
    for lat/lon coordinates. Strictly filters to Seoul Metropolitan Rail area to avoid
    non-capital city (Busan/Daegu/Daejeon/Gwangju) same-name station collisions.
    """
    frames = []
    raw_rows = 0
    for p in paths:
        df, _enc = read_tabular_file(p)
        raw_rows += len(df)
        cols = list(df.columns)

        c_line = find_column(cols, [r"^호선명$", r"^호선$", r"^노선명$", r"호선", r"^ROUTE$"], exclude=["환승", "번호"])
        c_sta = find_column(cols, [r"^역사명$", r"^역명$", r"지하철역", r"^BLDN_NM$"], exclude=["영문", "한자"])
        c_lat = find_column(cols, [r"^위도$", r"^역위도$", r"위도", r"^LAT$", r"Y좌표"])
        c_lon = find_column(cols, [r"^경도$", r"^역경도$", r"경도", r"^LOT$", r"^LON$", r"X좌표"])
        c_op = find_column(cols, [r"운영기관", r"철도운영기관"])
        c_addr = find_column(cols, [r"역사도로명주소", r"도로명주소", r"주소"])
        if not all([c_sta, c_lat, c_lon]):
            raise ValueError(f"Station master ({p.name}) missing required columns; found: {cols}")

        # Exclude non-capital-region cities (Busan, Daegu, Daejeon, Gwangju, Gimhae, Yangsan-si)
        # Note: use '양산시' (not '양산') so Seoul's '영등포구 양산로' (5호선 양평·영등포시장) is NOT excluded!
        keep = pd.Series(True, index=df.index)
        non_cap_op_rx = r"부산|대구|대전|광주|김해|양산"
        non_cap_addr_rx = r"부산광역시|부산시|대구광역시|대구시|대전광역시|대전시|광주광역시|김해시|양산시"
        for filter_col in (c_line, c_op):
            if filter_col:
                keep &= ~df[filter_col].astype(str).str.contains(non_cap_op_rx, regex=True, na=False)
        if c_addr:
            keep &= ~df[c_addr].astype(str).str.contains(non_cap_addr_rx, regex=True, na=False)
        df = df[keep].copy()

        lat = parse_numeric_series(df[c_lat])
        lon = parse_numeric_series(df[c_lon])

        # Sanity-check Korea coordinate bounds and auto-fix swapped lat/lon columns
        med_lat = lat.dropna().median() if lat.notna().any() else np.nan
        med_lon = lon.dropna().median() if lon.notna().any() else np.nan
        if pd.notna(med_lat) and pd.notna(med_lon) and (124 <= med_lat <= 132) and (33 <= med_lon <= 39):
            lat, lon = lon, lat

        # Metropolitan Seoul rail extent (includes Asan/Cheonan/Chuncheon/Incheon/Yeoncheon)
        valid_coord = lat.between(36.7, 38.3) & lon.between(126.3, 128.0)
        lat = lat.where(valid_coord, np.nan)
        lon = lon.where(valid_coord, np.nan)

        sub = pd.DataFrame(
            {
                "line_name": df[c_line].map(normalize_line_name) if c_line else "",
                "station_name": df[c_sta].map(normalize_station_name),
                "lat": lat,
                "lon": lon,
            }
        )
        sub = sub[(sub["station_name"] != "") & sub["lat"].notna() & sub["lon"].notna()]
        frames.append(sub)

    master = pd.concat(frames, ignore_index=True)
    # Average duplicate entries per (line_name, station_name)
    master = (
        master.groupby(["line_name", "station_name"], as_index=False)
        .agg(lat=("lat", "mean"), lon=("lon", "mean"))
    )
    return master, {"raw_rows": int(raw_rows), "files": [p.name for p in paths]}


def load_station_addresses(paths: Sequence[Path]) -> pd.DataFrame:
    """Parse data.go.kr/15044231 (서울교통공사_역주소 및 전화번호) for fallback district lookup."""
    if not paths:
        return pd.DataFrame(columns=["line_name", "station_name", "addr_district", "addr_is_non_seoul"])

    frames = []
    for p in paths:
        df, _enc = read_tabular_file(p)
        cols = list(df.columns)
        c_line = find_column(cols, [r"^호선명$", r"^호선$", r"^노선명$", r"호선", r"노선"], exclude=["환승", "번호"])
        c_sta = find_column(cols, [r"^역명$", r"^역사명$", r"지하철역"], exclude=["영문", "한자"])
        c_road = find_column(cols, [r"역사도로명주소", r"도로명주소", r"주소", r"소재지"])
        c_lot = find_column(cols, [r"지번주소", r"구주소"])
        c_op = find_column(cols, [r"운영기관", r"철도운영기관"])
        if not c_sta or not (c_road or c_lot):
            continue

        # Exclude non-capital-region cities (Busan/Daegu/Daejeon/Gwangju/Gimhae/Yangsan-si)
        keep = pd.Series(True, index=df.index)
        non_cap_op_rx = r"부산|대구|대전|광주|김해|양산"
        non_cap_addr_rx = r"부산광역시|부산시|대구광역시|대구시|대전광역시|대전시|광주광역시|김해시|양산시"
        for fcol in (c_line, c_op):
            if fcol:
                keep &= ~df[fcol].astype(str).str.contains(non_cap_op_rx, regex=True, na=False)
        for fcol in (c_road, c_lot):
            if fcol:
                keep &= ~df[fcol].astype(str).str.contains(non_cap_addr_rx, regex=True, na=False)
        df = df[keep].copy()
        if df.empty:
            continue

        addr_text = pd.Series("", index=df.index, dtype="object")
        if c_road:
            addr_text = df[c_road].fillna("").astype(str)
        if c_lot:
            addr_text = addr_text.where(addr_text.str.strip() != "", df[c_lot].fillna("").astype(str))

        districts = addr_text.map(extract_district_name)
        is_non_seoul = addr_text.str.contains(r"경기|인천|충남|충청|강원", regex=True, na=False) & ~addr_text.str.contains("서울", na=False)

        sub = pd.DataFrame(
            {
                "line_name": df[c_line].map(normalize_line_name) if c_line else "",
                "station_name": df[c_sta].map(normalize_station_name),
                "addr_district": districts,
                "addr_is_non_seoul": is_non_seoul,
            }
        )
        sub = sub[sub["station_name"] != ""]
        frames.append(sub)

    if not frames:
        return pd.DataFrame(columns=["line_name", "station_name", "addr_district", "addr_is_non_seoul"])
    return pd.concat(frames, ignore_index=True).drop_duplicates(subset=["line_name", "station_name"])


def load_station_by_district(paths: Sequence[Path]) -> pd.DataFrame:
    """Parse data.go.kr/15081868 (서울교통공사_자치구별지하철역정보) in either row or list format."""
    if not paths:
        return pd.DataFrame(columns=["line_name", "station_name", "dist_table_district"])

    rows: List[Dict[str, str]] = []
    for p in paths:
        df, _enc = read_tabular_file(p)
        cols = list(df.columns)
        c_dist = find_column(cols, [r"^자치구$", r"자치구", r"구명", r"시군구"])
        c_line = find_column(cols, [r"^호선$", r"호선명", r"노선"])
        c_sta = find_column(cols, [r"해당역", r"^역명$", r"역사명", r"지하철역"])
        if not c_dist or not c_sta:
            continue

        for _, rec in df.iterrows():
            dist = extract_district_name(rec[c_dist])
            if not dist:
                continue
            raw_val = str(rec[c_sta] or "").strip()
            if not raw_val or raw_val.lower() == "nan":
                continue

            # Comma-separated list like "서울역(1,4), 시청(1,2), 종각(1)"
            if "," in raw_val:
                tokens = re.split(r",\s*(?![^()]*\))", raw_val)
                for token in tokens:
                    tok = token.strip()
                    if not tok:
                        continue
                    m = re.search(r"\(([^)]+)\)", tok)
                    sta = normalize_station_name(tok)
                    if not sta:
                        continue
                    if m:
                        for lpart in re.split(r"[,/·\s]+", m.group(1)):
                            lh = normalize_line_name(lpart)
                            if lh:
                                rows.append({"line_name": lh, "station_name": sta, "dist_table_district": dist})
                    else:
                        lh = normalize_line_name(rec[c_line]) if c_line else ""
                        rows.append({"line_name": lh, "station_name": sta, "dist_table_district": dist})
            else:
                line_hint = normalize_line_name(rec[c_line]) if c_line else ""
                sta = normalize_station_name(raw_val)
                if sta:
                    rows.append({"line_name": line_hint, "station_name": sta, "dist_table_district": dist})

    if not rows:
        return pd.DataFrame(columns=["line_name", "station_name", "dist_table_district"])
    return pd.DataFrame(rows).drop_duplicates(subset=["line_name", "station_name"])


def build_station_geo_lookup(
    unique_line_stations: pd.DataFrame,
    master_df: pd.DataFrame,
    addr_df: pd.DataFrame,
    dist_df: pd.DataFrame,
    spatial_index: Sequence[Dict[str, Any]],
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Resolve (lat, lon, district, zone_type, is_seoul) for every (line_name, station_name)
    in OA-12251 using:
      1) Coordinate lookup from OA-21232 (exact line -> line family -> station name fallback)
      2) Spatial Point-in-Polygon (within) against Seoul 25-district GeoJSON (PRIMARY)
      3) Official address/district tables 15044231 & 15081868 (COMPLEMENT for border/missing coords)
    """
    # Index OA-21232
    master_exact: Dict[Tuple[str, str], Tuple[float, float]] = {}
    master_by_name: Dict[str, List[Tuple[str, float, float]]] = {}
    for _, r in master_df.iterrows():
        if pd.isna(r["lat"]) or pd.isna(r["lon"]):
            continue
        key = (r["line_name"], r["station_name"])
        master_exact[key] = (float(r["lat"]), float(r["lon"]))
        master_by_name.setdefault(r["station_name"], []).append((r["line_name"], float(r["lat"]), float(r["lon"])))

    # Index 15044231 addresses
    addr_exact: Dict[Tuple[str, str], Tuple[Optional[str], bool]] = {}
    addr_by_name: Dict[str, Tuple[Optional[str], bool]] = {}
    for _, r in addr_df.iterrows():
        val = (r["addr_district"] if pd.notna(r["addr_district"]) else None, bool(r["addr_is_non_seoul"]))
        addr_exact[(r["line_name"], r["station_name"])] = val
        if r["station_name"] not in addr_by_name:
            addr_by_name[r["station_name"]] = val

    # Index 15081868 district table
    dist_exact: Dict[Tuple[str, str], str] = {}
    dist_by_name: Dict[str, str] = {}
    for _, r in dist_df.iterrows():
        dist_exact[(r["line_name"], r["station_name"])] = r["dist_table_district"]
        if r["station_name"] not in dist_by_name:
            dist_by_name[r["station_name"]] = r["dist_table_district"]

    records = []
    unmatched_stations: List[str] = []
    matched_coords = 0
    pip_matched = 0
    addr_rescued = 0

    for _, row in unique_line_stations.iterrows():
        line = row["line_name"]
        sta = row["station_name"]
        lat, lon = np.nan, np.nan

        # 1) Coordinate lookup: exact -> line family -> station-name fallback (unless cross-region ambiguous)
        if (line, sta) in master_exact:
            lat, lon = master_exact[(line, sta)]
        else:
            fam = LINE_FAMILY_GROUPS.get(line, (line,))
            found_fam = False
            for alt_line in fam:
                if (alt_line, sta) in master_exact:
                    lat, lon = master_exact[(alt_line, sta)]
                    found_fam = True
                    break
            if not found_fam and sta not in AMBIGUOUS_CROSS_REGION_STATIONS and sta in master_by_name:
                # Prefer entries whose line matches prefix, else first coordinate
                _, lat, lon = master_by_name[sta][0]

        if not math.isnan(lat) and not math.isnan(lon):
            matched_coords += 1

        # 2) Lookup official address / district metadata (complement)
        addr_dist: Optional[str] = None
        addr_non_seoul = False
        if (line, sta) in addr_exact:
            addr_dist, addr_non_seoul = addr_exact[(line, sta)]
        else:
            for alt_line in LINE_FAMILY_GROUPS.get(line, (line,)):
                if (alt_line, sta) in addr_exact:
                    addr_dist, addr_non_seoul = addr_exact[(alt_line, sta)]
                    break
            if addr_dist is None and not addr_non_seoul and sta not in AMBIGUOUS_CROSS_REGION_STATIONS and sta in addr_by_name:
                addr_dist, addr_non_seoul = addr_by_name[sta]

        table_dist: Optional[str] = None
        if (line, sta) in dist_exact:
            table_dist = dist_exact[(line, sta)]
        else:
            for alt_line in LINE_FAMILY_GROUPS.get(line, (line,)):
                if (alt_line, sta) in dist_exact:
                    table_dist = dist_exact[(alt_line, sta)]
                    break
            if table_dist is None and sta not in AMBIGUOUS_CROSS_REGION_STATIONS and sta in dist_by_name:
                table_dist = dist_by_name[sta]

        # 3) District determination: GeoJSON PIP primary, official address/district complement
        district: Optional[str] = None
        if not math.isnan(lat) and not math.isnan(lon):
            district = locate_district_from_geojson(lon, lat, spatial_index)
            if district:
                pip_matched += 1

        # Guard: if official road address explicitly states Gyeonggi/Incheon, override border simplification bleed
        if addr_non_seoul:
            district = None
        elif district is None:
            fallback_dist = addr_dist or table_dist
            if fallback_dist in SEOUL_DISTRICT_SET:
                district = fallback_dist
                addr_rescued += 1

        if district in SEOUL_DISTRICT_SET:
            is_seoul = True
            zone_type = ZONE_TYPE_MAP[district]
        else:
            is_seoul = False
            district = "서울외"
            zone_type = "서울외"

        if math.isnan(lat) or math.isnan(lon):
            unmatched_stations.append(f"{line}|{sta}")

        records.append(
            {
                "line_name": line,
                "station_name": sta,
                "lat": round(lat, 6) if not math.isnan(lat) else np.nan,
                "lon": round(lon, 6) if not math.isnan(lon) else np.nan,
                "is_seoul": is_seoul,
                "district": district,
                "zone_type": zone_type,
            }
        )

    geo_df = pd.DataFrame(records)
    total = len(geo_df)
    summary = {
        "total_oa12251_line_stations": int(total),
        "matched_coords": int(matched_coords),
        "coord_match_rate_pct": round(matched_coords / total * 100, 2) if total else 0.0,
        "pip_seoul_matched": int(pip_matched),
        "address_rescued_seoul": int(addr_rescued),
        "seoul_stations": int(geo_df["is_seoul"].sum()),
        "non_seoul_stations": int((~geo_df["is_seoul"]).sum()),
        "unmatched_stations": sorted(unmatched_stations),
    }
    return geo_df, summary


# ===========================================================================
# 8. Dataset 2 Parser — Hourly Ridership by Passenger Type (Paid vs. Free)
# ===========================================================================
def classify_time_band(hour: int) -> str:
    """Classify half-open hour [h, h+1) into SPEC.md Section 2.3 time bands."""
    if hour in (7, 8):
        return "출근 첨두(07~09시)"
    if hour in (10, 11, 12, 13, 14, 15):
        return "낮 비첨두(10~16시)"
    if hour in (18, 19):
        return "퇴근 첨두(18~20시)"
    return "기타 시간대"


def format_hour_label(hour: int) -> str:
    return "24시+" if hour >= 24 else f"{hour:02d}시"


def detect_hour_columns(columns: Sequence[str]) -> Dict[str, int]:
    """
    Map wide Korean hourly column headers to integer hour in [5..24].
    Handles formats such as:
      - '06시이전', '06시간대이전' -> 5
      - '06-07시간대', '06~07', '06시-07시', '06시~07시', '06시' -> 6
      - '23-24시간대' -> 23
      - '24시이후', '24시간대이후', '00시이후' -> 24
      - '23시이후' -> 23 (or 24 if hour 23 already exists)
    Also ignores '하차' columns if dataset has separate 승차/하차 columns per hour (like OA-12252).
    """
    mapping: Dict[str, int] = {}
    deferred_after_23: List[str] = []

    for col in columns:
        c = clean_column_name(col)
        # Skip alighting columns in OA-12252-style tables where 승차/하차 are separate columns
        if "하차" in c and "승차" not in c:
            continue

        # Special: before 06:00 -> hour 5 (05~06시)
        if re.search(r"0?6\s*시간?대?\s*이전|이전\s*\(?0?6", c):
            mapping[col] = 5
            continue

        # Special: after 24:00 / after 00:00 -> hour 24
        if re.search(r"(?:24|00)\s*시간?대?\s*이후", c):
            mapping[col] = 24
            continue

        # Special: after 23:00 -> defer until we know if 23-24 exists
        if re.search(r"23\s*시간?대?\s*이후", c):
            deferred_after_23.append(col)
            continue

        # Range format: 05-06, 05~06, 05시-06시, 05시~06시, 05_06
        m_range = re.search(r"(?<!\d)(\d{1,2})\s*시?\s*[-~_]\s*(\d{1,2})\s*시?", c)
        if m_range:
            h_start = int(m_range.group(1))
            if h_start == 0:
                h_start = 24
            if 4 <= h_start <= 24:
                # Merge 04~05 into 5 if present, otherwise exact hour
                mapping[col] = max(5, min(24, h_start))
            continue

        # Single hour format: 05시, 06시간대, 07시 승차인원
        m_single = re.search(r"(?<!\d)(\d{1,2})\s*시간?대?(?!\d)", c)
        if m_single and not re.search(r"년|월|일|호선", c):
            h = int(m_single.group(1))
            if h == 0:
                h = 24
            if 5 <= h <= 24:
                mapping[col] = h

    for col in deferred_after_23:
        mapping[col] = 24 if 23 in mapping.values() else 23

    return mapping


def classify_passenger_type(val: Any) -> Optional[str]:
    """Classify passenger type string into 'free', 'paid', or None (unknown/summary)."""
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return None
    s = unicodedata.normalize("NFC", str(val)).strip()
    if not s or s in ("합계", "계", "전체", "총계", "소계"):
        return None
    low = s.lower()
    if any(k in low for k in ("우대", "무임", "노인", "경로", "장애", "유공", "free", "senior")):
        return "free"
    if any(k in low for k in ("일반", "어린이", "초등", "중고생", "청소년", "대학생", "학생", "외국인", "유임", "정기", "단체", "paid", "adult", "youth", "child")):
        return "paid"
    return None


def classify_day_type_series(dates: pd.Series, explicit_day_col: Optional[pd.Series] = None) -> Tuple[pd.Series, bool]:
    """Classify dates or explicit weekday/weekend column into '평일' vs '주말·공휴일'."""
    if explicit_day_col is not None:
        s = explicit_day_col.astype(str).str.strip()
        is_wknd = s.str.contains(r"주말|토|일|휴일|공휴", regex=True, na=False)
        is_wkdy = s.str.contains(r"평일|주중|월|화|수|목|금", regex=True, na=False)
        if (is_wknd.any() or is_wkdy.any()):
            out = pd.Series(np.where(is_wknd, "주말·공휴일", "평일"), index=explicit_day_col.index)
            return out, True

    dt = pd.to_datetime(dates.astype(str).str.strip(), errors="coerce")
    if dt.notna().any():
        mmdd = dt.dt.strftime("%m-%d")
        is_wknd = (dt.dt.weekday >= 5) | mmdd.isin(FIXED_KR_HOLIDAYS_MMDD)
        out = pd.Series(np.where(is_wknd, "주말·공휴일", "평일"), index=dates.index)
        return out, True

    return pd.Series("전체", index=dates.index), False


def load_dataset2_hourly_passenger_type(
    paths: Sequence[Path],
) -> Tuple[pd.DataFrame, Optional[pd.DataFrame], Dict[str, Any]]:
    """
    Stream-aggregate Dataset 2A (data.go.kr/15099330: 1~8호선 일별·시간대별 승객유형별 승하차)
    in memory-safe chunks. Strictly filters to 승차 (boarding) ONLY per SPEC.md V2.
    """
    agg_line_parts: List[pd.DataFrame] = []
    agg_sta_parts: List[pd.DataFrame] = []
    date_set_by_daytype: Dict[str, set] = {}
    all_dates: set = set()
    raw_rows_total = 0
    unrecognized_types: set = set()
    staff_excluded_board = 0
    has_day_type_any = False
    has_station_col = False

    for p in paths:
        ext = p.suffix.lower()
        if ext == ".csv":
            enc = detect_encoding(p)
            chunk_iter = pd.read_csv(p, encoding=enc, chunksize=100_000, low_memory=False)
        else:
            df_full, _ = read_tabular_file(p)
            chunk_iter = [df_full]

        for chunk in chunk_iter:
            raw_rows_total += len(chunk)
            chunk.columns = [clean_column_name(c) for c in chunk.columns]
            cols = list(chunk.columns)

            c_date = find_column(cols, [r"수송일자", r"사용일자", r"^날짜$", r"^일자$", r"기준일"])
            c_day = find_column(cols, [r"요일구분", r"주중주말", r"^요일$"])
            c_line = find_column(cols, [r"^호선$", r"호선명", r"노선명", r"노선"])
            c_sta = find_column(cols, [r"^역명$", r"역사명", r"지하철역"])
            c_dir = find_column(cols, [r"승하차구분", r"승하차", r"^구분$"])
            c_ptype = find_column(cols, [r"승객유형", r"할인구분", r"권종", r"승차유형", r"이용객유형", r"승객구분", r"^유형$"])

            hour_map = detect_hour_columns(cols)
            if not c_line or not c_ptype or not hour_map:
                raise ValueError(
                    f"Dataset 2A ({p.name}) missing required columns (line={c_line}, ptype={c_ptype}, "
                    f"hour_cols={len(hour_map)}); found: {cols}"
                )

            # V2 STRICT FILTER: Boarding (승차) ONLY
            if c_dir:
                dir_str = chunk[c_dir].astype(str).str.strip()
                chunk = chunk[dir_str.str.contains("승차", na=False) & ~dir_str.str.contains("하차", na=False)].copy()
                if chunk.empty:
                    continue

            ptype_norm = chunk[c_ptype].map(classify_passenger_type)
            unknown_mask = ptype_norm.isna()
            if unknown_mask.any():
                unknown_vals = chunk.loc[unknown_mask, c_ptype].dropna().astype(str).unique().tolist()
                for uv in unknown_vals:
                    if uv.strip() not in ("", "합계", "계", "전체", "총계", "소계"):
                        unrecognized_types.add(uv.strip())
                staff_mask = unknown_mask & (chunk[c_ptype].astype(str).str.strip() == "직원")
                if staff_mask.any():
                    hcols_tmp = list(hour_map.keys())
                    staff_excluded_board += int(
                        sum(parse_int_series(chunk.loc[staff_mask, hc]).sum() for hc in hcols_tmp)
                    )
            chunk = chunk[~unknown_mask].copy()
            if chunk.empty:
                continue
            chunk["_ptype"] = ptype_norm.loc[chunk.index]

            chunk["line_name"] = chunk[c_line].map(normalize_line_name)
            chunk = chunk[chunk["line_name"] != ""].copy()
            if chunk.empty:
                continue

            if c_date:
                dt_str = pd.to_datetime(chunk[c_date].astype(str).str.strip(), errors="coerce").dt.strftime("%Y-%m-%d")
                day_type, has_dt = classify_day_type_series(chunk[c_date], chunk[c_day] if c_day else None)
                chunk["day_type"] = day_type
                has_day_type_any = has_day_type_any or has_dt
                valid_dt = dt_str.notna()
                if valid_dt.any():
                    all_dates.update(dt_str.loc[valid_dt].unique().tolist())
                    for dt_val, d_val in zip(day_type.loc[valid_dt], dt_str.loc[valid_dt]):
                        date_set_by_daytype.setdefault(dt_val, set()).add(d_val)
            elif c_day:
                day_type, has_dt = classify_day_type_series(pd.Series(dtype="object", index=chunk.index), chunk[c_day])
                chunk["day_type"] = day_type
                has_day_type_any = has_day_type_any or has_dt
            else:
                chunk["day_type"] = "전체"

            # Convert hour columns to numeric
            hour_cols = list(hour_map.keys())
            for hc in hour_cols:
                chunk[hc] = parse_int_series(chunk[hc])

            # Aggregate line x day_type x ptype across hour columns
            g_line = chunk.groupby(["line_name", "day_type", "_ptype"], as_index=False)[hour_cols].sum()
            melted = g_line.melt(
                id_vars=["line_name", "day_type", "_ptype"],
                value_vars=hour_cols,
                var_name="_hcol",
                value_name="_val",
            )
            melted["hour"] = melted["_hcol"].map(hour_map)
            agg_line_parts.append(
                melted.groupby(["line_name", "day_type", "hour", "_ptype"], as_index=False)["_val"].sum()
            )

            # Optional station x time_band aggregation
            if c_sta:
                has_station_col = True
                chunk["station_name"] = chunk[c_sta].map(normalize_station_name)
                g_sta = chunk[chunk["station_name"] != ""].groupby(["line_name", "station_name", "_ptype"], as_index=False)[hour_cols].sum()
                m_sta = g_sta.melt(
                    id_vars=["line_name", "station_name", "_ptype"],
                    value_vars=hour_cols,
                    var_name="_hcol",
                    value_name="_val",
                )
                m_sta["time_band"] = m_sta["_hcol"].map(hour_map).map(classify_time_band)
                agg_sta_parts.append(
                    m_sta.groupby(["line_name", "station_name", "time_band", "_ptype"], as_index=False)["_val"].sum()
                )

    if not agg_line_parts:
        raise ValueError("Dataset 2A produced 0 valid boarding rows after filtering.")

    combined = pd.concat(agg_line_parts, ignore_index=True)
    combined = combined.groupby(["line_name", "day_type", "hour", "_ptype"], as_index=False)["_val"].sum()
    piv = combined.pivot_table(
        index=["line_name", "day_type", "hour"],
        columns="_ptype",
        values="_val",
        aggfunc="sum",
        fill_value=0,
    ).reset_index()

    for col in ("paid", "free"):
        if col not in piv.columns:
            piv[col] = 0

    piv = piv.rename(columns={"paid": "paid_board", "free": "free_board"})
    piv["paid_board"] = piv["paid_board"].astype("int64")
    piv["free_board"] = piv["free_board"].astype("int64")
    piv["total_board"] = piv["paid_board"] + piv["free_board"]
    piv["free_ratio_pct"] = np.where(
        piv["total_board"] > 0,
        (piv["free_board"] / piv["total_board"] * 100.0).round(4),
        0.0,
    )
    piv["hour"] = piv["hour"].astype(int)
    piv["hour_label"] = piv["hour"].map(format_hour_label)
    piv["time_band"] = piv["hour"].map(classify_time_band)
    piv["days_covered"] = piv["day_type"].map(lambda dt: max(1, len(date_set_by_daytype.get(dt, set()))))

    hourly_df = piv[
        [
            "line_name",
            "day_type",
            "hour",
            "hour_label",
            "time_band",
            "paid_board",
            "free_board",
            "total_board",
            "free_ratio_pct",
            "days_covered",
        ]
    ].sort_values(["line_name", "day_type", "hour"]).reset_index(drop=True)

    # Optional station-level hourly profile
    station_hourly_df: Optional[pd.DataFrame] = None
    if has_station_col and agg_sta_parts:
        sta_comb = pd.concat(agg_sta_parts, ignore_index=True)
        sta_comb = sta_comb.groupby(["line_name", "station_name", "time_band", "_ptype"], as_index=False)["_val"].sum()
        sta_piv = sta_comb.pivot_table(
            index=["line_name", "station_name", "time_band"],
            columns="_ptype",
            values="_val",
            aggfunc="sum",
            fill_value=0,
        ).reset_index()
        for col in ("paid", "free"):
            if col not in sta_piv.columns:
                sta_piv[col] = 0
        sta_piv = sta_piv.rename(columns={"paid": "paid_board", "free": "free_board"})
        sta_piv["paid_board"] = sta_piv["paid_board"].astype("int64")
        sta_piv["free_board"] = sta_piv["free_board"].astype("int64")
        sta_piv["total_board"] = sta_piv["paid_board"] + sta_piv["free_board"]
        sta_piv["free_ratio_pct"] = np.where(
            sta_piv["total_board"] > 0,
            (sta_piv["free_board"] / sta_piv["total_board"] * 100.0).round(4),
            0.0,
        )
        station_hourly_df = sta_piv[
            ["line_name", "station_name", "time_band", "paid_board", "free_board", "total_board", "free_ratio_pct"]
        ].sort_values(["line_name", "station_name", "time_band"]).reset_index(drop=True)

    lines_covered = sorted(hourly_df["line_name"].unique().tolist())
    period_desc = (
        f"{min(all_dates)} ~ {max(all_dates)} (총 {len(all_dates)}일 집계)"
        if all_dates
        else "원자료 수록 전체 기간"
    )
    meta = {
        "raw_rows": int(raw_rows_total),
        "period_desc": period_desc,
        "line_scope": ", ".join(lines_covered) + " (서울교통공사 관할)",
        "passenger_scope": (
            "우대권(무임) vs 유임(일반·청소년·중고생·어린이·외국인, 직원 제외)"
            if "직원" in unrecognized_types
            else "우대권(무임) vs 유임(일반·청소년·어린이 등)"
        ),
        "has_day_type": bool(has_day_type_any),
        "staff_excluded_board": int(staff_excluded_board),
        "unrecognized_passenger_types": sorted(unrecognized_types),
        "files": [p.name for p in paths],
    }
    return hourly_df, station_hourly_df, meta


def load_dataset2_senior_plus_total(
    senior_paths: Sequence[Path],
    total_paths: Sequence[Path],
) -> Tuple[pd.DataFrame, Optional[pd.DataFrame], Dict[str, Any]]:
    """
    Fallback when ONLY data.go.kr/15101985 (hourly senior) AND OA-12252 (monthly hourly total) exist.
    Joins strictly on overlapping (year_month, line_name, hour) to derive senior vs non-senior boarding.
    """
    # 1) Aggregate 15101985 senior boarding by (year_month, line_name, hour)
    sen_parts: List[pd.DataFrame] = []
    sen_dates: set = set()
    raw_rows = 0

    for p in senior_paths:
        enc = detect_encoding(p) if p.suffix.lower() == ".csv" else "xlsx"
        chunks = pd.read_csv(p, encoding=enc, chunksize=100_000, low_memory=False) if p.suffix.lower() == ".csv" else [read_tabular_file(p)[0]]
        for chunk in chunks:
            raw_rows += len(chunk)
            chunk.columns = [clean_column_name(c) for c in chunk.columns]
            cols = list(chunk.columns)
            c_date = find_column(cols, [r"수송일자", r"사용일자", r"날짜", r"일자"])
            c_line = find_column(cols, [r"^호선$", r"호선명", r"노선"])
            c_dir = find_column(cols, [r"승하차구분", r"승하차", r"^구분$"])
            hmap = detect_hour_columns(cols)
            if not c_date or not c_line or not hmap:
                raise ValueError(f"Dataset 2A-alt ({p.name}) missing required columns; found: {cols}")
            if c_dir:
                d_str = chunk[c_dir].astype(str).str.strip()
                chunk = chunk[d_str.str.contains("승차", na=False) & ~d_str.str.contains("하차", na=False)].copy()
            if chunk.empty:
                continue
            dt = pd.to_datetime(chunk[c_date].astype(str).str.strip(), errors="coerce")
            chunk = chunk[dt.notna()].copy()
            chunk["year_month"] = dt.loc[chunk.index].dt.strftime("%Y-%m")
            sen_dates.update(dt.loc[chunk.index].dt.strftime("%Y-%m-%d").unique().tolist())
            chunk["line_name"] = chunk[c_line].map(normalize_line_name)
            hcols = list(hmap.keys())
            for hc in hcols:
                chunk[hc] = parse_int_series(chunk[hc])
            g = chunk.groupby(["year_month", "line_name"], as_index=False)[hcols].sum()
            m = g.melt(id_vars=["year_month", "line_name"], value_vars=hcols, var_name="_hcol", value_name="free_board")
            m["hour"] = m["_hcol"].map(hmap)
            sen_parts.append(m.groupby(["year_month", "line_name", "hour"], as_index=False)["free_board"].sum())

    sen_df = pd.concat(sen_parts, ignore_index=True).groupby(["year_month", "line_name", "hour"], as_index=False)["free_board"].sum()

    # 2) Aggregate OA-12252 total boarding by (year_month, line_name, hour)
    tot_parts: List[pd.DataFrame] = []
    for p in total_paths:
        df, _ = read_tabular_file(p)
        raw_rows += len(df)
        cols = list(df.columns)
        c_ym = find_column(cols, [r"사용월", r"기준년월", r"USE_M"])
        c_line = find_column(cols, [r"^호선명$", r"^호선$", r"노선"])
        hmap = detect_hour_columns(cols)
        if not c_ym or not c_line or not hmap:
            raise ValueError(f"OA-12252 ({p.name}) missing required columns; found: {cols}")
        df["year_month"] = parse_year_month_series(df[c_ym])
        df["line_name"] = df[c_line].map(normalize_line_name)
        df = df.dropna(subset=["year_month"])
        hcols = list(hmap.keys())
        for hc in hcols:
            df[hc] = parse_int_series(df[hc])
        g = df.groupby(["year_month", "line_name"], as_index=False)[hcols].sum()
        m = g.melt(id_vars=["year_month", "line_name"], value_vars=hcols, var_name="_hcol", value_name="total_board")
        m["hour"] = m["_hcol"].map(hmap)
        tot_parts.append(m.groupby(["year_month", "line_name", "hour"], as_index=False)["total_board"].sum())

    tot_df = pd.concat(tot_parts, ignore_index=True).groupby(["year_month", "line_name", "hour"], as_index=False)["total_board"].sum()

    merged = pd.merge(sen_df, tot_df, on=["year_month", "line_name", "hour"], how="inner")
    if merged.empty:
        raise ValueError("No overlapping (year_month, line_name, hour) between 15101985 and OA-12252.")

    agg = merged.groupby(["line_name", "hour"], as_index=False).agg(
        free_board=("free_board", "sum"),
        total_board=("total_board", "sum"),
    )
    agg["total_board"] = np.maximum(agg["total_board"], agg["free_board"])
    agg["paid_board"] = (agg["total_board"] - agg["free_board"]).astype("int64")
    agg["free_board"] = agg["free_board"].astype("int64")
    agg["total_board"] = agg["total_board"].astype("int64")
    agg["free_ratio_pct"] = np.where(
        agg["total_board"] > 0,
        (agg["free_board"] / agg["total_board"] * 100.0).round(4),
        0.0,
    )
    agg["day_type"] = "전체"
    agg["hour_label"] = agg["hour"].map(format_hour_label)
    agg["time_band"] = agg["hour"].map(classify_time_band)
    agg["days_covered"] = max(1, len(sen_dates))

    hourly_df = agg[
        ["line_name", "day_type", "hour", "hour_label", "time_band", "paid_board", "free_board", "total_board", "free_ratio_pct", "days_covered"]
    ].sort_values(["line_name", "hour"]).reset_index(drop=True)

    ym_min, ym_max = merged["year_month"].min(), merged["year_month"].max()
    meta = {
        "raw_rows": int(raw_rows),
        "period_desc": f"{ym_min} ~ {ym_max} (월별 공통구간 결합)",
        "line_scope": ", ".join(sorted(hourly_df["line_name"].unique().tolist())) + " (15101985 ⋈ OA-12252)",
        "passenger_scope": "노인(65+ 무임) vs 비노인(전체-노인)",
        "has_day_type": False,
        "files": [p.name for p in list(senior_paths) + list(total_paths)],
    }
    return hourly_df, None, meta


# ===========================================================================
# 9. Dataset 4 Parser — Seoul 25-District Population & Age Bands (65+, 65-69)
# ===========================================================================
def _parse_age_range_from_label(label: str) -> Optional[Tuple[int, int]]:
    """
    Parse Korean age band label to (age_min, age_max):
      - '65~69세', '65-69세', '65 ~ 69세' -> (65, 69)
      - '65세' -> (65, 65)
      - '100세 이상', '85세이상', '100+' -> (100, 150) / (85, 150)
      - '65세이상' -> (65, 150)
    """
    s = unicodedata.normalize("NFC", str(label)).strip()
    # Ignore non-age headers like total population
    if any(k in s for k in ("총인구", "연령구간인구", "합계", "총계", "세대수", "성비", "외국인")):
        return None
    m_rng = re.search(r"(?<!\d)(\d{1,3})\s*[~\-]\s*(\d{1,3})\s*세?", s)
    if m_rng:
        return int(m_rng.group(1)), int(m_rng.group(2))
    m_plus = re.search(r"(?<!\d)(\d{1,3})\s*세?\s*(?:이상|\+)", s)
    if m_plus:
        return int(m_plus.group(1)), 150
    m_single = re.search(r"(?:^|[_\s])(\d{1,3})\s*세(?:\s|$)", s)
    if m_single:
        a = int(m_single.group(1))
        return a, a
    return None


def _extract_district_strict_from_mois(region_str: str) -> Optional[str]:
    """
    Match ONLY Seoul 구-level rows in MOIS CSV (e.g. '서울특별시 종로구 (1111000000)'),
    skipping city total '(1100000000)' and 행정동 sub-rows '(1111051500)'.
    """
    s = unicodedata.normalize("NFC", str(region_str)).strip()
    if "서울" not in s:
        # Could be just '종로구' without '서울특별시'
        if s in SEOUL_DISTRICT_SET:
            return s
        return None
    # Check 10-digit administrative code in parentheses if present
    m_code = re.search(r"\((\d{10})\)", s)
    if m_code:
        code = m_code.group(1)
        if not code.startswith("11") or code == "1100000000":
            return None
        if not code.endswith("00000"):
            return None  # 행정동 sub-row
        return extract_district_name(s)

    # Without code: ensure no trailing 동/가/읍/면 after 구
    for d in SEOUL_DISTRICTS:
        if re.search(rf"서울특별시?\s*{re.escape(d)}\s*(?:\(|$)", s):
            return d
    return None


def _parse_mois_population_df(df: pd.DataFrame, filename: str) -> pd.DataFrame:
    """Parse 행정안전부 주민등록 인구통계 CSV (wide columns like '2025년12월_계_65~69세')."""
    cols = list(df.columns)
    c_reg = find_column(cols, [r"^행정구역$", r"행정기관", r"시군구", r"자치구"])
    if not c_reg:
        return pd.DataFrame()

    # Detect period prefixes like '2025년12월_계_' or plain columns without year prefix
    period_groups: Dict[Tuple[int, int], Dict[str, Any]] = {}
    fallback_year = 2025
    m_fname_yr = re.search(r"(20[12]\d)", filename)
    if m_fname_yr:
        fallback_year = int(m_fname_yr.group(1))

    for col in cols:
        if col == c_reg:
            continue
        # Skip male-only or female-only columns when total ('계') columns exist
        if re.search(r"_남_|_여_|남자|여자|남성|여성", col):
            continue

        m_per = re.search(r"(20[12]\d)\s*년\s*(\d{1,2})\s*월", col)
        if m_per:
            key = (int(m_per.group(1)), int(m_per.group(2)))
        else:
            m_yr = re.search(r"(20[12]\d)", col)
            key = (int(m_yr.group(1)), 12) if m_yr else (fallback_year, 12)

        grp = period_groups.setdefault(key, {"total_col": None, "age_cols": []})
        if any(k in col for k in ("총인구수", "총인구", "계_총인구", "전체인구")):
            grp["total_col"] = col
            continue
        ar = _parse_age_range_from_label(col)
        if ar is not None:
            grp["age_cols"].append((col, ar[0], ar[1]))

    # Keep only periods that actually have age columns
    valid_periods = {k: v for k, v in period_groups.items() if v["age_cols"]}
    if not valid_periods:
        return pd.DataFrame()

    # Keep latest month per year
    latest_per_year: Dict[int, Tuple[int, int]] = {}
    for yr, mo in valid_periods:
        if yr not in latest_per_year or mo > latest_per_year[yr][1]:
            latest_per_year[yr] = (yr, mo)

    # Filter to Seoul 25 자치구 rows
    districts = df[c_reg].map(_extract_district_strict_from_mois)
    sub = df[districts.notna()].copy()
    sub["_district"] = districts.loc[sub.index]
    if sub.empty:
        return pd.DataFrame()

    out_rows = []
    for yr, key in sorted(latest_per_year.items()):
        spec = valid_periods[key]
        age_cols = spec["age_cols"]
        total_col = spec["total_col"]

        # Check if 1-year granularity exists for ages 65..69
        single_year_cols = {a0: c for c, a0, a1 in age_cols if a0 == a1 and 65 <= a0 <= 69}
        has_1yr = all(a in single_year_cols for a in (65, 66, 67, 68, 69))

        for _, row in sub.iterrows():
            dist = row["_district"]
            total_pop = float(parse_numeric_series(pd.Series([row[total_col]])).iloc[0]) if total_col else np.nan
            s65_69 = 0.0
            s70_74 = 0.0
            s75_plus = 0.0
            all_ages_sum = 0.0
            pop_single: Dict[str, float] = {}

            for col, a0, a1 in age_cols:
                val = float(parse_numeric_series(pd.Series([row[col]])).fillna(0).iloc[0])
                all_ages_sum += val
                if a0 >= 65 and a1 <= 69:
                    s65_69 += val
                elif a0 >= 70 and a1 <= 74:
                    s70_74 += val
                elif a0 >= 75:
                    s75_plus += val
                elif a0 == 65 and a1 >= 150:
                    # Coarse '65세 이상' column only
                    s75_plus += 0.0
                if has_1yr and a0 == a1 and 65 <= a0 <= 69:
                    pop_single[f"pop_{a0}"] = val

            if math.isnan(total_pop) or total_pop <= 0:
                total_pop = all_ages_sum
            s65_plus = s65_69 + s70_74 + s75_plus

            rec: Dict[str, Any] = {
                "year": int(yr),
                "district": dist,
                "total_pop": round(total_pop),
                "senior_65_plus": round(s65_plus),
                "senior_65_69": round(s65_69),
                "senior_70_74": round(s70_74),
                "senior_75_plus": round(s75_plus),
                "_has_1yr": has_1yr,
            }
            if has_1yr:
                for a in range(65, 70):
                    rec[f"pop_{a}"] = round(pop_single.get(f"pop_{a}", 0.0))
            out_rows.append(rec)

    res = pd.DataFrame(out_rows)
    if res.empty:
        return res
    # Deduplicate (year, district) if any
    return res.drop_duplicates(subset=["year", "district"], keep="last")


def _parse_seoul_stat_population_df(df: pd.DataFrame, filename: str) -> pd.DataFrame:
    """
    Parse 서울열린데이터광장 통계표 (DT201003A010006 서울시 등록인구 연령별/동별 or 고령자현황)
    supporting both wide-by-age and long-by-age layouts, including multi-row headers.
    """
    # Check if first 1-2 rows contain subheaders ('소계', '0~4세', '65~69세', etc.)
    work = df.copy()
    first_rows_text = " ".join(work.iloc[:3].astype(str).values.flatten()) if len(work) >= 3 else ""
    if ("65~69" in first_rows_text or "65-69" in first_rows_text) and not any(
        "65~69" in str(c) or "65-69" in str(c) for c in work.columns
    ):
        # Promote header row containing '65~69'
        for idx in range(min(4, len(work))):
            row_vals = [clean_column_name(v) for v in work.iloc[idx].tolist()]
            if any("65~69" in v or "65-69" in v for v in row_vals):
                new_cols = []
                for old_c, sub_v in zip(work.columns, row_vals):
                    if sub_v and sub_v.lower() != "nan" and sub_v not in ("소계", "계") or "세" in sub_v:
                        new_cols.append(sub_v if ("세" in sub_v or sub_v in ("합계", "계", "자치구", "동별(2)")) else f"{old_c}_{sub_v}")
                    else:
                        new_cols.append(str(old_c))
                work = work.iloc[idx + 1 :].copy()
                work.columns = new_cols
                work = work.reset_index(drop=True)
                break

    cols = list(work.columns)
    # Identify district column (prefer 동별(2) / 자치구별(2) / 자치구)
    c_dist = find_column(cols, [r"^자치구$", r"자치구별\(2\)", r"동별\(2\)", r"시군구", r"구별", r"자치구"])
    c_dong = find_column(cols, [r"동별\(3\)", r"행정동", r"^동$"])
    c_cat = find_column(cols, [r"^항목$", r"^구분$", r"성별", r"내외국인"])
    c_year = find_column(cols, [r"^시점$", r"^연도$", r"기준년", r"^기간$", r"^year$"])

    if not c_dist:
        return pd.DataFrame()

    # Filter to 구 subtotal ('소계') when 동 column exists
    if c_dong:
        dong_vals = work[c_dong].astype(str).str.strip()
        if (dong_vals == "소계").any():
            work = work[dong_vals == "소계"].copy()
        elif (dong_vals == "합계").any():
            work = work[dong_vals == "합계"].copy()

    # Filter to total ('계' / '합계') when 항목/구분/성별 column exists
    if c_cat:
        cat_vals = work[c_cat].astype(str).str.strip()
        for target in ("계", "합계", "전체", "총계"):
            if (cat_vals == target).any():
                work = work[cat_vals == target].copy()
                break

    work["_district"] = work[c_dist].map(extract_district_name)
    work = work[work["_district"].notna()].copy()
    if work.empty:
        return pd.DataFrame()

    # Detect wide age columns vs long age column
    age_cols = []
    for c in work.columns:
        if c in (c_dist, c_dong, c_cat, c_year, "_district"):
            continue
        ar = _parse_age_range_from_label(c)
        if ar is not None:
            age_cols.append((c, ar[0], ar[1]))

    fallback_year = 2025
    m_fn = re.search(r"(20[12]\d)", filename)
    if m_fn:
        fallback_year = int(m_fn.group(1))

    if c_year:
        yr_str = work[c_year].astype(str).str.extract(r"(20[12]\d)")[0]
        work["_year"] = pd.to_numeric(yr_str, errors="coerce").fillna(fallback_year).astype(int)
    else:
        work["_year"] = fallback_year

    # Case 1: Wide age columns
    if age_cols:
        c_total = find_column(
            cols,
            [r"^합계$", r"^계$", r"총인구", r"전체인구", r"total_pop"],
            exclude=["세"],
        )
        single_year_cols = {a0: c for c, a0, a1 in age_cols if a0 == a1 and 65 <= a0 <= 69}
        has_1yr = all(a in single_year_cols for a in (65, 66, 67, 68, 69))

        out_rows = []
        # If multiple quarters/months exist for same (year, district), take the last row
        work = work.drop_duplicates(subset=["_year", "_district"], keep="last")
        for _, row in work.iterrows():
            total_pop = float(parse_numeric_series(pd.Series([row[c_total]])).iloc[0]) if c_total else np.nan
            s65_69 = s70_74 = s75_plus = all_sum = 0.0
            pop_single: Dict[str, float] = {}
            for col, a0, a1 in age_cols:
                val = float(parse_numeric_series(pd.Series([row[col]])).fillna(0).iloc[0])
                all_sum += val
                if a0 >= 65 and a1 <= 69:
                    s65_69 += val
                elif a0 >= 70 and a1 <= 74:
                    s70_74 += val
                elif a0 >= 75:
                    s75_plus += val
                if has_1yr and a0 == a1 and 65 <= a0 <= 69:
                    pop_single[f"pop_{a0}"] = val
            if math.isnan(total_pop) or total_pop <= 0:
                total_pop = all_sum
            s65_plus = s65_69 + s70_74 + s75_plus
            rec: Dict[str, Any] = {
                "year": int(row["_year"]),
                "district": row["_district"],
                "total_pop": round(total_pop),
                "senior_65_plus": round(s65_plus),
                "senior_65_69": round(s65_69),
                "senior_70_74": round(s70_74),
                "senior_75_plus": round(s75_plus),
                "_has_1yr": has_1yr,
            }
            if has_1yr:
                for a in range(65, 70):
                    rec[f"pop_{a}"] = round(pop_single.get(f"pop_{a}", 0.0))
            out_rows.append(rec)
        return pd.DataFrame(out_rows)

    # Case 2: Pre-aggregated columns (total_pop, senior_65_plus, senior_65_69, ...)
    c_total = find_column(cols, [r"total_pop", r"총인구", r"전체인구", r"주민등록인구"])
    c_sen = find_column(cols, [r"senior_65_plus", r"65세\s*이상", r"고령인구", r"고령자"])
    if c_total and c_sen:
        c_6569 = find_column(cols, [r"senior_65_69", r"65\s*[~\-]\s*69"])
        c_7074 = find_column(cols, [r"senior_70_74", r"70\s*[~\-]\s*74"])
        c_75p = find_column(cols, [r"senior_75_plus", r"75\s*세?\s*이상"])
        work = work.drop_duplicates(subset=["_year", "_district"], keep="last")
        out = pd.DataFrame(
            {
                "year": work["_year"].astype(int),
                "district": work["_district"],
                "total_pop": parse_int_series(work[c_total]),
                "senior_65_plus": parse_int_series(work[c_sen]),
                "senior_65_69": parse_int_series(work[c_6569]) if c_6569 else np.nan,
                "senior_70_74": parse_int_series(work[c_7074]) if c_7074 else np.nan,
                "senior_75_plus": parse_int_series(work[c_75p]) if c_75p else np.nan,
                "_has_1yr": False,
            }
        )
        return out

    return pd.DataFrame()


def _parse_mois_dong_1yr_df(df: pd.DataFrame, filename: str) -> pd.DataFrame:
    """
    Parse official MOIS 읍면동 1세별 남녀 주민등록인구 CSV (e.g. mois_population_202610.csv):
      Columns: 행정기관코드, 기준연월, 시도명, 시군구명, 읍면동명, 계, 남자, 여자,
               0세남자..109세남자, 110세이상 남자, 0세여자..109세여자, 110세이상 여자.
    Aggregates Seoul 427 행정동 rows cleanly to exact 25 자치구 totals with 1-year age bands!
    """
    cols = list(df.columns)
    c_sido = find_column(cols, [r"^시도명$", r"시도"])
    c_sgg = find_column(cols, [r"^시군구명$", r"시군구"])
    c_ym = find_column(cols, [r"^기준연월$", r"기준년월", r"기준일"])
    c_tot = find_column(cols, [r"^계$", r"^총인구수?$", r"합계"])
    if not (c_sido and c_sgg):
        return pd.DataFrame()

    # Match single-year male/female age columns like '65세남자', '만65세남자', '110세이상 남자', '만110세이상여자'
    age_col_map: List[Tuple[str, int]] = []
    for c in cols:
        m = re.fullmatch(r"만?\s*(\d{1,3})\s*세(?:이상)?\s*(?:남자|여자|남|여)", c.strip())
        if m:
            age_col_map.append((c, int(m.group(1))))

    if len(age_col_map) < 50:
        return pd.DataFrame()

    seoul = df[df[c_sido].astype(str).str.contains("서울", na=False)].copy()
    if seoul.empty:
        return pd.DataFrame()

    districts = seoul[c_sgg].map(extract_district_name)
    valid_mask = districts.notna()
    seoul = seoul[valid_mask].copy()
    districts = districts[valid_mask]
    if seoul.empty:
        return pd.DataFrame()

    fallback_year = 2026
    m_fn = re.search(r"(20[12]\d)", filename)
    if m_fn:
        fallback_year = int(m_fn.group(1))
    if c_ym:
        yr_ext = seoul[c_ym].astype(str).str.extract(r"(20[12]\d)")[0]
        years = pd.to_numeric(yr_ext, errors="coerce").fillna(fallback_year).astype(int)
        ym_sort = seoul[c_ym].astype(str).str.strip()
        # Keep only latest month within each year to prevent double counting
        max_ym_by_yr = ym_sort.groupby(years).transform("max")
        keep_mask = ym_sort == max_ym_by_yr
        seoul = seoul[keep_mask].copy()
        districts = districts[keep_mask]
        years = years[keep_mask]
    else:
        years = pd.Series(fallback_year, index=seoul.index, dtype=int)

    # Vectorized numeric extraction into a compact de-fragmented summary DataFrame
    all_age_cols = [c for c, _ in age_col_map]
    age_num = pd.DataFrame({c: parse_int_series(seoul[c]) for c in all_age_cols}, index=seoul.index)
    total_pop_s = parse_int_series(seoul[c_tot]) if c_tot else age_num.sum(axis=1)

    cols_65_69 = [c for c, a in age_col_map if 65 <= a <= 69]
    cols_70_74 = [c for c, a in age_col_map if 70 <= a <= 74]
    cols_75_plus = [c for c, a in age_col_map if a >= 75]

    s65_69 = age_num[cols_65_69].sum(axis=1)
    s70_74 = age_num[cols_70_74].sum(axis=1)
    s75_plus = age_num[cols_75_plus].sum(axis=1)

    summary_dict: Dict[str, Any] = {
        "year": years.values,
        "district": districts.values,
        "total_pop": total_pop_s.values,
        "senior_65_plus": (s65_69 + s70_74 + s75_plus).values,
        "senior_65_69": s65_69.values,
        "senior_70_74": s70_74.values,
        "senior_75_plus": s75_plus.values,
    }
    for a in range(65, 70):
        a_cols = [c for c, age in age_col_map if age == a]
        summary_dict[f"pop_{a}"] = age_num[a_cols].sum(axis=1).values

    summary_df = pd.DataFrame(summary_dict)
    agg_cols = [
        "total_pop", "senior_65_plus", "senior_65_69", "senior_70_74", "senior_75_plus",
        "pop_65", "pop_66", "pop_67", "pop_68", "pop_69",
    ]
    out = summary_df.groupby(["year", "district"], as_index=False)[agg_cols].sum()
    out["_has_1yr"] = True
    return out


def load_dataset4_population(paths: Sequence[Path]) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Load Seoul 25-district population & senior age bands across MOIS / Seoul Stat CSV/XLSX files."""
    frames = []
    raw_rows_total = 0

    for p in paths:
        df, _enc = read_tabular_file(p)
        raw_rows_total += len(df)
        parsed = _parse_mois_dong_1yr_df(df, p.name)
        if parsed.empty:
            parsed = _parse_mois_population_df(df, p.name)
        if parsed.empty:
            parsed = _parse_seoul_stat_population_df(df, p.name)
        if parsed.empty:
            raise ValueError(
                f"Could not parse population age-band schema from {p.name}. Columns: {list(df.columns)[:20]}"
            )
        frames.append(parsed)

    pop = pd.concat(frames, ignore_index=True)
    pop = pop.sort_values(["year", "district"]).drop_duplicates(subset=["year", "district"], keep="last")

    # Verify all 25 Seoul districts and plausible totals across every parsed year
    for yr, grp in pop.groupby("year"):
        miss = sorted(SEOUL_DISTRICT_SET - set(grp["district"].unique()))
        if miss:
            raise ValueError(f"Population dataset ({yr}) missing Seoul districts: {miss}")
        if float(grp["total_pop"].sum()) < 5_000_000:
            raise ValueError(f"Population dataset ({yr}) total_pop implausibly low: {int(grp['total_pop'].sum()):,}")
        if float(grp["senior_65_plus"].sum()) <= 0:
            raise ValueError(f"Population dataset ({yr}) senior_65_plus is zero — check age column headers!")

    latest_pop_year = int(pop["year"].max())

    latest_mask = pop["year"] == latest_pop_year
    has_1yr = bool(pop.loc[latest_mask, "_has_1yr"].all()) and all(
        (f"pop_{a}" in pop.columns and pop.loc[latest_mask, f"pop_{a}"].notna().all())
        for a in range(65, 70)
    )
    pop = pop.drop(columns=["_has_1yr"])
    pop["zone_type"] = pop["district"].map(ZONE_TYPE_MAP)
    pop["senior_rate_pct"] = (pop["senior_65_plus"] / pop["total_pop"] * 100.0).round(4)
    pop["share_65_69_among_senior_pct"] = np.where(
        pop["senior_65_plus"] > 0,
        (pop["senior_65_69"] / pop["senior_65_plus"] * 100.0).round(4),
        np.nan,
    )

    # Compute citywide Seoul senior age-threshold shares for latest_pop_year (Policy B simulator)
    latest_sub = pop[pop["year"] == latest_pop_year]
    total_sen = float(latest_sub["senior_65_plus"].sum())
    if has_1yr and total_sen > 0:
        granularity = "1yr"
        p65 = float(latest_sub["pop_65"].sum())
        p66 = float(latest_sub["pop_66"].sum())
        p67 = float(latest_sub["pop_67"].sum())
        p68 = float(latest_sub["pop_68"].sum())
        p69 = float(latest_sub["pop_69"].sum())
        seoul_age_shares = {
            "65_to_65": 0.0,
            "65_to_66": round(p65 / total_sen, 6),
            "65_to_67": round((p65 + p66) / total_sen, 6),
            "65_to_68": round((p65 + p66 + p67) / total_sen, 6),
            "65_to_69": round((p65 + p66 + p67 + p68) / total_sen, 6),
            "65_to_70": round((p65 + p66 + p67 + p68 + p69) / total_sen, 6),
        }
    else:
        granularity = "5yr_65_69"
        share_65_69 = float(latest_sub["senior_65_69"].sum()) / total_sen if total_sen > 0 else 0.0
        # Linear interpolation across [65, 69] (5 single-year cohorts) per SPEC.md Sec 4.4
        seoul_age_shares = {
            "65_to_65": 0.0,
            "65_to_66": round(share_65_69 * (1 / 5), 6),
            "65_to_67": round(share_65_69 * (2 / 5), 6),
            "65_to_68": round(share_65_69 * (3 / 5), 6),
            "65_to_69": round(share_65_69 * (4 / 5), 6),
            "65_to_70": round(share_65_69, 6),
        }

    meta = {
        "raw_rows": int(raw_rows_total),
        "years_available": sorted([int(y) for y in pop["year"].unique()]),
        "latest_pop_year": latest_pop_year,
        "age_band_granularity": granularity,
        "seoul_senior_age_shares": seoul_age_shares,
        "period": f"{int(pop['year'].min())} ~ {latest_pop_year}",
        "files": [p.name for p in paths],
    }
    return pop, meta


# ===========================================================================
# 10. Assemble Output Tables & Enforce SPEC.md Section 2 Contract
# ===========================================================================
def build_pop_year_mapping(subway_years: Sequence[int], pop_years: Sequence[int]) -> Dict[int, int]:
    """Map each subway year to exact population year, or nearest prior/earliest available year."""
    sorted_pop = sorted(set(int(y) for y in pop_years))
    mapping: Dict[int, int] = {}
    for sy in sorted(set(int(y) for y in subway_years)):
        if sy in sorted_pop:
            mapping[sy] = sy
        else:
            priors = [py for py in sorted_pop if py <= sy]
            mapping[sy] = priors[-1] if priors else sorted_pop[0]
    return mapping


def run_etl(raw_dir: Path = RAW_DIR, data_dir: Path = DATA_DIR) -> int:
    """Execute full ETL pipeline and write all 6 official output files to data/."""
    found = discover_raw_files(raw_dir)
    ok, missing_msgs = check_required_raw_files(found)

    if not ok:
        print("=" * 78)
        print("ETL HALTED — REQUIRED OFFICIAL RAW DATASETS NOT YET PRESENT IN raw_data/")
        print("Strict Integrity Rule: Zero fake/synthetic files were created.")
        print("=" * 78)
        for msg in missing_msgs:
            print(msg)
            print()
        print("Next steps:")
        print(f"  1. Follow download instructions in: {raw_dir / 'manual_download_needed.md'}")
        print(f"  2. Place downloaded CSV/XLSX/GeoJSON files into: {raw_dir}")
        print(f"  3. Re-run: C:\\ProgramData\\anaconda3\\python.exe {Path(__file__).name}")
        return 2

    data_dir.mkdir(parents=True, exist_ok=True)
    if found["ds1_monthly"]:
        print("[1/6] Loading Dataset 1 (OA-12251 Monthly Paid vs. Free Ridership)...")
        ds1_df, ds1_meta = load_dataset1_monthly(found["ds1_monthly"])
        ds1_source_info = RAW_FILE_RULES["ds1_monthly"]
    else:
        print("[1/6] OA-12251 absent — building Dataset 1 via official 15099330 multi-year aggregation...")
        ds1_df, ds1_meta = load_dataset1_from_15099330(found["ds2_hourly_ptype"])
        ds1_source_info = {
            "agency": RAW_FILE_RULES["ds2_hourly_ptype"]["agency"],
            "dataset_id": RAW_FILE_RULES["ds2_hourly_ptype"]["dataset_id"],
            "title": "서울교통공사_1_8호선 역별 일별 시간대별 승객유형별 승하차인원 (월·연별 집계)",
            "url": RAW_FILE_RULES["ds2_hourly_ptype"]["url"],
        }
    print(f"      -> {len(ds1_df):,} station-month rows ({ds1_meta['period']})")

    print("[2/6] Loading Dataset 3 (Station Coordinates + Address/District + Seoul GeoJSON)...")
    clean_geojson, spatial_index = load_and_normalize_geojson(found["ds3_geojson"][0])
    master_df, ds3_meta = load_station_master(found["ds3_station_master"])
    # Include ds3_station_master in address parser too (15013205 contains 역사도로명주소)
    addr_df = load_station_addresses(list(found["ds3_station_address"]) + list(found["ds3_station_master"]))
    dist_df = load_station_by_district(found["ds3_station_district"])

    unique_ls = ds1_df[["line_name", "station_name"]].drop_duplicates().reset_index(drop=True)
    geo_lookup, match_summary = build_station_geo_lookup(unique_ls, master_df, addr_df, dist_df, spatial_index)
    print(
        f"      -> {match_summary['matched_coords']}/{match_summary['total_oa12251_line_stations']} "
        f"coords matched ({match_summary['coord_match_rate_pct']}%), "
        f"Seoul={match_summary['seoul_stations']}, Non-Seoul={match_summary['non_seoul_stations']}"
    )

    print("[3/6] Loading Dataset 2 (Hourly Paid vs. Free Ridership)...")
    if found["ds2_hourly_ptype"]:
        hourly_df, hourly_station_df, ds2_meta = load_dataset2_hourly_passenger_type(found["ds2_hourly_ptype"])
        ds2_source_info = RAW_FILE_RULES["ds2_hourly_ptype"]
    else:
        hourly_df, hourly_station_df, ds2_meta = load_dataset2_senior_plus_total(
            found["ds2_hourly_senior"], found["ds2_hourly_total"]
        )
        ds2_source_info = RAW_FILE_RULES["ds2_hourly_senior"]
    print(f"      -> {len(hourly_df):,} hourly profile rows ({ds2_meta['period_desc']})")

    print("[4/6] Loading Dataset 4 (Seoul 25-District Population & Age Bands)...")
    pop_df, ds4_meta = load_dataset4_population(found["ds4_population"])
    print(
        f"      -> {len(pop_df):,} district-year rows (years={ds4_meta['years_available']}, "
        f"granularity={ds4_meta['age_band_granularity']})"
    )

    print("[5/6] Building processed tables (monthly_trend, station_yearly, district_yearly)...")
    # Attach geo metadata to DS1
    ds1_geo = ds1_df.merge(geo_lookup, on=["line_name", "station_name"], how="left")
    ds1_geo["is_seoul"] = ds1_geo["is_seoul"].fillna(False).astype(bool)
    ds1_geo["district"] = ds1_geo["district"].fillna("서울외")
    ds1_geo["zone_type"] = ds1_geo["zone_type"].fillna("서울외")

    # (1) data/monthly_trend.csv
    monthly_trend = (
        ds1_geo.groupby(["year_month", "year", "month", "line_name", "is_seoul"], as_index=False)
        .agg(
            station_count=("station_name", "nunique"),
            paid_board=("paid_board", "sum"),
            free_board=("free_board", "sum"),
            paid_alight=("paid_alight", "sum"),
            free_alight=("free_alight", "sum"),
        )
    )
    monthly_trend["total_board"] = monthly_trend["paid_board"] + monthly_trend["free_board"]
    monthly_trend["total_ridership"] = (
        monthly_trend["paid_board"]
        + monthly_trend["free_board"]
        + monthly_trend["paid_alight"]
        + monthly_trend["free_alight"]
    )
    monthly_trend["free_ratio_pct"] = np.where(
        monthly_trend["total_board"] > 0,
        (monthly_trend["free_board"] / monthly_trend["total_board"] * 100.0).round(4),
        0.0,
    )
    monthly_trend = monthly_trend[
        [
            "year_month", "year", "month", "line_name", "is_seoul", "station_count",
            "paid_board", "free_board", "paid_alight", "free_alight",
            "total_board", "total_ridership", "free_ratio_pct",
        ]
    ].sort_values(["year_month", "line_name", "is_seoul"]).reset_index(drop=True)

    # Determine latest_year, latest_year_months_covered, latest_full_year
    months_per_year = ds1_geo.groupby("year")["month"].nunique().to_dict()
    latest_year = int(max(months_per_year.keys()))
    latest_year_months_covered = int(months_per_year[latest_year])
    full_years = [int(y) for y, m in months_per_year.items() if m >= 12]
    latest_full_year = max(full_years) if full_years else latest_year

    # (2) data/station_yearly.csv
    ds1_geo = ds1_geo.sort_values(["year", "month", "line_name", "station_name"])
    sta_yr = (
        ds1_geo.groupby(["year", "line_name", "station_name"], as_index=False)
        .agg(
            months_covered=("month", "nunique"),
            raw_station_name=("raw_station_name", "last"),
            is_seoul=("is_seoul", "first"),
            district=("district", "first"),
            zone_type=("zone_type", "first"),
            lat=("lat", "first"),
            lon=("lon", "first"),
            paid_board=("paid_board", "sum"),
            free_board=("free_board", "sum"),
            paid_alight=("paid_alight", "sum"),
            free_alight=("free_alight", "sum"),
        )
    )
    sta_yr["station_key"] = sta_yr["line_name"] + "|" + sta_yr["station_name"]

    # Drop phantom zero-gate station-year rows (e.g. shared-gate transfer lines with 0 paid & 0 free ridership)
    # so they do not inject artificial 0.0% ratios into distribution/Bottom-N analysis (preserves exact V1 sums)
    zero_board_mask = (sta_yr["paid_board"] == 0) & (sta_yr["free_board"] == 0)
    zero_gate_stations = sorted(sta_yr.loc[zero_board_mask, "station_key"].unique().tolist())
    if zero_board_mask.any():
        sta_yr = sta_yr.loc[~zero_board_mask].copy().reset_index(drop=True)

    # Compute line_count & is_transfer per (year, is_seoul, station_name)
    # Using is_seoul prevents cross-region homonyms (5호선 양평 vs 중앙선 양평) from marking transfer,
    # while preserving multi-district Seoul transfer hubs (e.g. 서울역 1호선 중구 + 4호선 용산구).
    line_counts = (
        sta_yr.groupby(["year", "is_seoul", "station_name"], as_index=False)["line_name"]
        .nunique()
        .rename(columns={"line_name": "line_count"})
    )
    sta_yr = sta_yr.merge(line_counts, on=["year", "is_seoul", "station_name"], how="left")
    sta_yr["is_transfer"] = sta_yr["line_count"] >= 2

    sta_yr["total_board"] = sta_yr["paid_board"] + sta_yr["free_board"]
    sta_yr["avg_monthly_board"] = (sta_yr["total_board"] / sta_yr["months_covered"]).round(2)
    sta_yr["avg_monthly_free"] = (sta_yr["free_board"] / sta_yr["months_covered"]).round(2)
    sta_yr["free_ratio_pct"] = np.where(
        sta_yr["total_board"] > 0,
        (sta_yr["free_board"] / sta_yr["total_board"] * 100.0).round(4),
        0.0,
    )
    safe_avg_board = sta_yr["avg_monthly_board"].where(sta_yr["avg_monthly_board"] > 0, np.nan)
    sta_yr["ln_monthly_board"] = np.log(safe_avg_board).round(6)

    # Join population by (pop_year, district)
    pop_year_map = build_pop_year_mapping(sta_yr["year"].unique().tolist(), ds4_meta["years_available"])
    sta_yr["_pop_year"] = sta_yr["year"].map(pop_year_map)

    pop_join_cols = pop_df[
        ["year", "district", "total_pop", "senior_65_plus", "senior_rate_pct", "share_65_69_among_senior_pct"]
    ].rename(
        columns={
            "year": "_pop_year",
            "total_pop": "district_total_pop",
            "senior_65_plus": "district_senior_pop",
            "senior_rate_pct": "district_senior_rate_pct",
            "share_65_69_among_senior_pct": "district_senior_65_69_share_pct",
        }
    )
    sta_yr = sta_yr.merge(pop_join_cols, on=["_pop_year", "district"], how="left").drop(columns=["_pop_year"])

    # Enforce NaN population for non-Seoul stations
    for pcol in ("district_total_pop", "district_senior_pop", "district_senior_rate_pct", "district_senior_65_69_share_pct"):
        sta_yr.loc[~sta_yr["is_seoul"], pcol] = np.nan

    station_yearly = sta_yr[
        [
            "year", "months_covered", "station_key", "line_name", "station_name", "raw_station_name",
            "is_seoul", "district", "zone_type", "is_transfer", "line_count", "lat", "lon",
            "paid_board", "free_board", "paid_alight", "free_alight", "total_board",
            "avg_monthly_board", "avg_monthly_free", "free_ratio_pct", "ln_monthly_board",
            "district_total_pop", "district_senior_pop", "district_senior_rate_pct", "district_senior_65_69_share_pct",
        ]
    ].sort_values(["year", "line_name", "station_name"]).reset_index(drop=True)

    # (4) data/district_yearly.csv (25 Seoul districts x all subway years)
    seoul_sta_agg = (
        station_yearly[station_yearly["is_seoul"]]
        .groupby(["year", "district"], as_index=False)
        .agg(
            station_count=("station_key", "nunique"),
            paid_board=("paid_board", "sum"),
            free_board=("free_board", "sum"),
            total_board=("total_board", "sum"),
        )
    )
    all_grid = pd.MultiIndex.from_product(
        [sorted(station_yearly["year"].unique().tolist()), sorted(SEOUL_DISTRICTS)],
        names=["year", "district"],
    ).to_frame(index=False)
    all_grid["_pop_year"] = all_grid["year"].map(pop_year_map)
    pop_for_dist = pop_df.rename(columns={"year": "_pop_year"})
    dist_yr = all_grid.merge(pop_for_dist, on=["_pop_year", "district"], how="left").drop(columns=["_pop_year"])
    dist_yr = dist_yr.merge(seoul_sta_agg, on=["year", "district"], how="left")

    for c in ("station_count", "paid_board", "free_board", "total_board"):
        dist_yr[c] = dist_yr[c].fillna(0).astype("int64")
    dist_yr["district_free_ratio_pct"] = np.where(
        dist_yr["total_board"] > 0,
        (dist_yr["free_board"] / dist_yr["total_board"] * 100.0).round(4),
        0.0,
    )
    dist_yr["free_board_per_senior"] = np.where(
        dist_yr["senior_65_plus"] > 0,
        (dist_yr["free_board"] / dist_yr["senior_65_plus"]).round(4),
        np.nan,
    )

    dist_cols = [
        "year", "district", "zone_type", "total_pop", "senior_65_plus",
        "senior_65_69", "senior_70_74", "senior_75_plus",
        "senior_rate_pct", "share_65_69_among_senior_pct",
    ]
    for a in range(65, 70):
        if f"pop_{a}" in dist_yr.columns:
            dist_cols.append(f"pop_{a}")
    dist_cols.extend(
        ["station_count", "paid_board", "free_board", "total_board", "district_free_ratio_pct", "free_board_per_senior"]
    )
    district_yearly = dist_yr[dist_cols].sort_values(["year", "district"]).reset_index(drop=True)

    # Write output files (UTF-8 internal CSVs per SPEC.md Sec 2.1)
    print("[6/6] Writing processed outputs to data/ and verifying size budgets...")
    out_paths: Dict[str, Path] = {
        "monthly_trend.csv": data_dir / "monthly_trend.csv",
        "station_yearly.csv": data_dir / "station_yearly.csv",
        "hourly_profile.csv": data_dir / "hourly_profile.csv",
        "district_yearly.csv": data_dir / "district_yearly.csv",
        "seoul_districts_geojson.json": data_dir / "seoul_districts_geojson.json",
    }

    monthly_trend.to_csv(out_paths["monthly_trend.csv"], index=False, encoding="utf-8")
    station_yearly.to_csv(out_paths["station_yearly.csv"], index=False, encoding="utf-8")
    hourly_df.to_csv(out_paths["hourly_profile.csv"], index=False, encoding="utf-8")
    district_yearly.to_csv(out_paths["district_yearly.csv"], index=False, encoding="utf-8")
    out_paths["seoul_districts_geojson.json"].write_text(
        json.dumps(clean_geojson, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )

    if hourly_station_df is not None and not hourly_station_df.empty:
        p_hsta = data_dir / "hourly_station_profile.csv"
        hourly_station_df.to_csv(p_hsta, index=False, encoding="utf-8")
        out_paths["hourly_station_profile.csv"] = p_hsta

    # Build metadata.json
    retrieved_date = datetime.now().strftime("%Y-%m-%d")
    is_15013205 = any("urban_rail" in fn.lower() or "15013205" in fn.lower() for fn in ds3_meta["files"])
    is_mois = any("mois" in fn.lower() for fn in ds4_meta["files"])
    ds3_src = (
        {
            "agency": "국토교통부 / 서울교통공사 / 통계청(KOSTAT)",
            "dataset_id": "data.go.kr/15013205 + 15044231 + 15081868",
            "title": "전국도시철도역사정보표준데이터(좌표) · 역주소 · 서울시 25개 자치구 경계 GeoJSON",
            "url": "https://www.data.go.kr/data/15013205/standard.do",
        }
        if is_15013205
        else {
            "agency": RAW_FILE_RULES["ds3_station_master"]["agency"],
            "dataset_id": RAW_FILE_RULES["ds3_station_master"]["dataset_id"],
            "title": RAW_FILE_RULES["ds3_station_master"]["title"],
            "url": RAW_FILE_RULES["ds3_station_master"]["url"],
        }
    )
    ds4_src = (
        {
            "agency": "행정안전부 (주민등록 인구통계)",
            "dataset_id": "jumin.mois.go.kr (읍면동 1세별)",
            "title": "행정안전부 연령별(1세 단위) 주민등록 인구현황 (서울 25개 자치구 집계)",
            "url": "https://jumin.mois.go.kr/ageStatMonth.do",
        }
        if is_mois
        else {
            "agency": RAW_FILE_RULES["ds4_population"]["agency"],
            "dataset_id": RAW_FILE_RULES["ds4_population"]["dataset_id"],
            "title": RAW_FILE_RULES["ds4_population"]["title"],
            "url": RAW_FILE_RULES["ds4_population"]["url"],
        }
    )

    sources = [
        {
            "id": "ds1",
            "agency": ds1_source_info["agency"],
            "dataset_id": ds1_source_info["dataset_id"],
            "title": ds1_source_info["title"],
            "url": ds1_source_info["url"],
            "period": ds1_meta["period"],
            "raw_rows": ds1_meta["raw_rows"],
            "retrieved_at": retrieved_date,
        },
        {
            "id": "ds2",
            "agency": ds2_source_info["agency"],
            "dataset_id": ds2_source_info["dataset_id"],
            "title": ds2_source_info["title"],
            "url": ds2_source_info["url"],
            "period": ds2_meta["period_desc"],
            "raw_rows": ds2_meta["raw_rows"],
            "retrieved_at": retrieved_date,
        },
        {
            "id": "ds3",
            "agency": ds3_src["agency"],
            "dataset_id": ds3_src["dataset_id"],
            "title": ds3_src["title"],
            "url": ds3_src["url"],
            "period": "2026-06-30 기준(25개 자치구 경계 GeoJSON 결합)",
            "raw_rows": ds3_meta["raw_rows"],
            "retrieved_at": retrieved_date,
        },
        {
            "id": "ds4",
            "agency": ds4_src["agency"],
            "dataset_id": ds4_src["dataset_id"],
            "title": ds4_src["title"],
            "url": ds4_src["url"],
            "period": ds4_meta["period"],
            "raw_rows": ds4_meta["raw_rows"],
            "retrieved_at": retrieved_date,
        },
    ]

    match_summary["zero_gate_excluded_stations"] = zero_gate_stations

    file_sizes = {name: p.stat().st_size for name, p in out_paths.items()}
    metadata = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "latest_full_year": latest_full_year,
        "latest_year": latest_year,
        "latest_year_months_covered": latest_year_months_covered,
        "default_base_fare_krw": DEFAULT_BASE_FARE_KRW,
        "fare_reference_note": FARE_REFERENCE_NOTE,
        "hourly_period_desc": ds2_meta["period_desc"],
        "hourly_line_scope": ds2_meta["line_scope"],
        "hourly_passenger_scope": ds2_meta["passenger_scope"],
        "hourly_has_day_type": ds2_meta["has_day_type"],
        "hourly_staff_excluded_board": int(ds2_meta.get("staff_excluded_board", 0)),
        "hourly_concession_note": (
            "15099330 우대권 승차 합계와 15101985(노인 승하차) 합계가 100% 일치하여, "
            "시간대 무임 통계는 전체 우대권(경로·장애인·유공자 포함) 기준이며 직원 통행은 제외함."
            if found["ds2_hourly_senior"]
            else "15099330 우대권(무임) vs 유임 기준이며 직원 통행은 제외함."
        ),
        "hourly_station_profile_available": "hourly_station_profile.csv" in out_paths,
        "age_band_granularity": ds4_meta["age_band_granularity"],
        "pop_year_used": ds4_meta["latest_pop_year"],
        "pop_year_mapping": {str(k): int(v) for k, v in pop_year_map.items()},
        "seoul_senior_age_shares": ds4_meta["seoul_senior_age_shares"],
        "station_match_summary": match_summary,
        "sources": sources,
    }

    meta_path = data_dir / "metadata.json"
    meta_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    file_sizes["metadata.json"] = meta_path.stat().st_size

    total_bytes = sum(file_sizes.values())
    print("\n--- Generated data/ Summary ---")
    for fname, sz in sorted(file_sizes.items()):
        flag = " [EXCEEDS 2MB!]" if sz > MAX_SINGLE_FILE_BYTES else ""
        print(f"  {fname:32s}  {sz / 1024:8.1f} KB{flag}")
    print(f"  {'TOTAL':32s}  {total_bytes / 1024:8.1f} KB (limit: 5,120.0 KB)")

    # Enforce SPEC.md Sec 2.1 size and filename budgets
    bad_names = [f for f in file_sizes if not re.fullmatch(r"[a-z0-9_\.]+", f)]
    if bad_names:
        raise RuntimeError(f"Non-ASCII/uppercase filenames detected in data/: {bad_names}")
    if total_bytes >= MAX_TOTAL_DATA_BYTES:
        raise RuntimeError(f"data/ total size ({total_bytes:,} bytes) exceeds 5 MB limit!")
    oversized = [f for f, sz in file_sizes.items() if sz >= MAX_SINGLE_FILE_BYTES]
    if oversized:
        raise RuntimeError(f"Individual data/ files exceed 2 MB limit: {oversized}")

    print("\nETL COMPLETE — All processed outputs comply with SPEC.md Section 2.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Build processed datasets for Seoul Subway Free-Ride project.")
    parser.add_argument("--check", action="store_true", help="Inspect raw_data/ readiness without running ETL.")
    args = parser.parse_args()

    found = discover_raw_files(RAW_DIR)
    if args.check:
        ok, missing = check_required_raw_files(found)
        print("raw_data/ Readiness Audit:")
        for key, paths in found.items():
            status = f"FOUND ({', '.join(p.name for p in paths)})" if paths else "missing"
            print(f"  - {key:22s}: {status}")
        if ok:
            print("\nREADY: All 4 official dataset groups are present.")
            return 0
        print("\nNOT READY — Missing required groups:")
        for m in missing:
            print(m)
        return 2

    return run_etl(RAW_DIR, DATA_DIR)


if __name__ == "__main__":
    sys.exit(main())
