"""Week 12 Streamlit Community Cloud pre-deployment automated verification script."""

from __future__ import annotations

import argparse
import ast
import py_compile
import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

IGNORED_DIRS = {".git", "raw_data", ".venv", "venv", "env", "__pycache__", ".pytest_cache", ".mypy_cache"}
ALLOWED_UPPER_DOCS = {"README.md", "SPEC.md", "DEPLOY_GUIDE.md", "LICENSE", "LICENSE.md"}
LOWERCASE_ASCII_RE = re.compile(r"^[a-z0-9._-]+$")
PINNED_REQ_RE = re.compile(r"^([A-Za-z0-9_.-]+)==([0-9][A-Za-z0-9._+-]*)$")

STDLIB_NAMES = getattr(sys, "stdlib_module_names", set())
LOCAL_PACKAGES = {"src", "app"}

HARDCODED_PATH_PATTERNS = (
    re.compile(r"[A-Za-z]:\\Users\\", re.IGNORECASE),
    re.compile(r"[A-Za-z]:/Users/", re.IGNORECASE),
    re.compile(r"/Users/[A-Za-z0-9._-]+/"),
    re.compile(r"/home/[A-Za-z0-9._-]+/"),
)

REQUIRED_DATA_FILES = (
    "monthly_trend.csv",
    "station_yearly.csv",
    "hourly_profile.csv",
    "district_yearly.csv",
    "seoul_districts_geojson.json",
    "metadata.json",
)


def _iter_repo_files(root: Path) -> list[Path]:
    files: list[Path] = []
    for path in root.rglob("*"):
        if any(part in IGNORED_DIRS for part in path.relative_to(root).parts):
            continue
        if path.is_file():
            files.append(path)
    return sorted(files)


def _collect_app_py_files(root: Path) -> list[Path]:
    py_files: list[Path] = []
    app_py = root / "app.py"
    if app_py.exists():
        py_files.append(app_py)
    src_dir = root / "src"
    if src_dir.exists():
        py_files.extend(sorted(src_dir.rglob("*.py")))
    return py_files


def _parse_requirements(req_path: Path) -> tuple[dict[str, str], list[str]]:
    pinned: dict[str, str] = {}
    errors: list[str] = []
    if not req_path.exists():
        return pinned, ["requirements.txt 파일이 존재하지 않습니다."]
    for idx, raw_line in enumerate(req_path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        m = PINNED_REQ_RE.match(line)
        if not m:
            errors.append(f"requirements.txt:{idx} 버전 고정 형식(==X.Y.Z) 위반: {line}")
            continue
        pkg, ver = m.group(1).lower(), m.group(2)
        pinned[pkg] = ver
    return pinned, errors


def _extract_top_level_imports(py_path: Path) -> set[str]:
    tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
    imports: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0 and node.module:
                imports.add(node.module.split(".")[0])
    return imports


def run_checks(allow_missing_data: bool = False) -> int:
    failures: list[str] = []
    warnings: list[str] = []
    passes: list[str] = []

    all_files = _iter_repo_files(PROJECT_ROOT)
    app_py_files = _collect_app_py_files(PROJECT_ROOT)

    # 1. Lowercase ASCII filenames (Week 12)
    bad_names: list[str] = []
    for fpath in all_files:
        rel = fpath.relative_to(PROJECT_ROOT)
        if rel.name == ".gitignore":
            continue
        # Conventional uppercase docs (README.md, SPEC.md, LICENSE) are allowed at any depth;
        # their parent directory names must still be lowercase ASCII.
        parts_to_check = rel.parts[:-1] if rel.name in ALLOWED_UPPER_DOCS else rel.parts
        for part in parts_to_check:
            if not LOWERCASE_ASCII_RE.match(part):
                bad_names.append(str(rel))
                break
    if bad_names:
        failures.append(f"[파일명 규칙 위반] 영문 소문자/숫자/_/- 외 문자 포함: {', '.join(bad_names)}")
    else:
        passes.append("1. 저장소 파일명 영문 소문자 ASCII 규칙 통과")

    # 2. Single file size < 25 MB & data/ total < 5 MB
    oversized: list[str] = []
    for fpath in all_files:
        sz_mb = fpath.stat().st_size / (1024 * 1024)
        if sz_mb > 25.0:
            oversized.append(f"{fpath.relative_to(PROJECT_ROOT)} ({sz_mb:.2f} MB)")
    if oversized:
        failures.append(f"[단일 파일 25MB 초과] {', '.join(oversized)}")
    else:
        passes.append("2. 모든 추적 대상 단일 파일 25MB 이하 통과")

    data_dir = PROJECT_ROOT / "data"
    if data_dir.exists():
        data_files = [p for p in data_dir.rglob("*") if p.is_file()]
        total_data_mb = sum(p.stat().st_size for p in data_files) / (1024 * 1024)
        missing_data = [f for f in REQUIRED_DATA_FILES if not (data_dir / f).exists()]
        if total_data_mb >= 5.0:
            failures.append(f"[data/ 용량 5MB 초과] 현재 {total_data_mb:.2f} MB")
        else:
            passes.append(f"3. data/ 총 용량 5MB 미만 통과 ({total_data_mb:.2f} MB)")
        if missing_data:
            msg = f"data/ 필수 파일 미생성 ({len(missing_data)}건): {', '.join(missing_data)}"
            if allow_missing_data:
                warnings.append(f"[ETL 대기] {msg}")
            else:
                failures.append(f"[필수 데이터 누락] {msg}")
        else:
            passes.append("3b. data/ 필수 6종 파일 존재 확인 통과")
    else:
        msg = "data/ 디렉터리가 아직 생성되지 않았습니다 (ETL 미실행)."
        if allow_missing_data:
            warnings.append(f"[ETL 대기] {msg}")
        else:
            failures.append(f"[필수 데이터 누락] {msg}")

    # 3. .gitignore checks
    gi_path = PROJECT_ROOT / ".gitignore"
    if not gi_path.exists():
        failures.append("[.gitignore 누락] .gitignore 파일이 없습니다.")
    else:
        gi_text = gi_path.read_text(encoding="utf-8")
        needed_entries = ("raw_data/", ".venv/", "__pycache__/", ".env")
        missing_gi = [e for e in needed_entries if e not in gi_text]
        if missing_gi:
            failures.append(f"[.gitignore 항목 누락] {', '.join(missing_gi)}")
        else:
            passes.append("4. .gitignore 필수 제외 항목(raw_data/, .venv/, __pycache__/, .env) 통과")

    # 4. Syntax check (py_compile) on app.py, src/*.py, scripts/predeploy_check.py
    syntax_targets = app_py_files + [Path(__file__).resolve()]
    syntax_errors: list[str] = []
    for py_file in syntax_targets:
        try:
            py_compile.compile(str(py_file), doraise=True)
        except py_compile.PyCompileError as exc:
            syntax_errors.append(f"{py_file.relative_to(PROJECT_ROOT)}: {exc}")
    if syntax_errors:
        failures.append("[문법 오류] " + " | ".join(syntax_errors))
    else:
        passes.append(f"5. Python 문법 검사(py_compile) {len(syntax_targets)}개 파일 통과")

    # 5. Zero matplotlib/seaborn, zero hardcoded user paths, zero width="stretch"
    forbidden_imports_found: list[str] = []
    hardcoded_paths_found: list[str] = []
    stretch_found: list[str] = []
    all_third_party_imports: set[str] = set()

    for py_file in app_py_files:
        rel = str(py_file.relative_to(PROJECT_ROOT))
        src_text = py_file.read_text(encoding="utf-8")
        imps = _extract_top_level_imports(py_file)
        for bad_pkg in ("matplotlib", "seaborn"):
            if bad_pkg in imps:
                forbidden_imports_found.append(f"{rel} ({bad_pkg})")
        for imp in imps:
            if imp not in STDLIB_NAMES and imp not in LOCAL_PACKAGES:
                all_third_party_imports.add(imp.lower())
        for pat in HARDCODED_PATH_PATTERNS:
            if pat.search(src_text):
                hardcoded_paths_found.append(rel)
                break
        if 'width="stretch"' in src_text or "width='stretch'" in src_text:
            stretch_found.append(rel)

    if forbidden_imports_found:
        failures.append(f"[100% Plotly 위반 — matplotlib/seaborn 금지] {', '.join(forbidden_imports_found)}")
    else:
        passes.append("6. 100% Plotly 검증 통과 (matplotlib/seaborn import 0건)")

    if hardcoded_paths_found:
        failures.append(f"[절대 사용자 경로 하드코딩 발견] {', '.join(hardcoded_paths_found)}")
    else:
        passes.append("7. 상대경로(Path(__file__)) 원칙 통과 (하드코딩 사용자 경로 0건)")

    if stretch_found:
        failures.append(f"[Streamlit 1.45.1 비호환 API width='stretch' 발견] {', '.join(stretch_found)}")
    else:
        passes.append("8. Streamlit 1.45.1 API 호환성 통과 (use_container_width=True 준수)")

    # 6. requirements.txt exact pinning & coverage
    pinned, req_errs = _parse_requirements(PROJECT_ROOT / "requirements.txt")
    failures.extend(req_errs)
    missing_reqs = sorted(pkg for pkg in all_third_party_imports if pkg not in pinned)
    if missing_reqs:
        failures.append(f"[requirements.txt 누락 패키지] {', '.join(missing_reqs)}")
    elif not req_errs:
        passes.append(
            f"9. requirements.txt 전체 import 패키지 버전 고정 통과 ({', '.join(f'{k}=={v}' for k, v in sorted(pinned.items()))})"
        )

    # 7. Core Week 11 guards presence check
    app_text = (PROJECT_ROOT / "app.py").read_text(encoding="utf-8") if (PROJECT_ROOT / "app.py").exists() else ""
    loader_text = (
        (PROJECT_ROOT / "src" / "data_loader.py").read_text(encoding="utf-8")
        if (PROJECT_ROOT / "src" / "data_loader.py").exists()
        else ""
    )
    guard_missing = []
    if "if view.empty:" not in app_text:
        guard_missing.append("app.py: `if view.empty:` 빈 선택 방어")
    if "@st.cache_data" not in loader_text:
        guard_missing.append("src/data_loader.py: `@st.cache_data` 캐시")
    if "utf-8-sig" not in loader_text:
        guard_missing.append("src/data_loader.py: `utf-8-sig` CSV 인코딩")
    if guard_missing:
        failures.append(f"[11주차 필수 가드 누락] {', '.join(guard_missing)}")
    else:
        passes.append("10. 11주차 핵심 가드(@st.cache_data, if view.empty, utf-8-sig) 확인 통과")

    # Output report
    print("=" * 72)
    print("Seoul Subway Free-Ride Dashboard — Week 12 Pre-Deploy Check")
    print("=" * 72)
    for item in passes:
        print(f"  [PASS] {item}")
    for item in warnings:
        print(f"  [WARN] {item}")
    for item in failures:
        print(f"  [FAIL] {item}")
    print("-" * 72)
    print(f"Summary: PASS={len(passes)} | WARN={len(warnings)} | FAIL={len(failures)}")
    print("=" * 72)
    return 1 if failures else 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify Week 12 Streamlit Cloud pre-deployment rules.")
    parser.add_argument(
        "--allow-missing-data",
        action="store_true",
        help="Treat missing data/ CSVs as warnings (useful before ETL runs).",
    )
    args = parser.parse_args()
    sys.exit(run_checks(allow_missing_data=args.allow_missing_data))


if __name__ == "__main__":
    main()
