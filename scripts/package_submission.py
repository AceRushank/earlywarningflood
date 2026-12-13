"""Package a clean, submission-ready HydroNexus_CREST_M08_Submission.zip archive."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
BUILD_ROOT = REPO_ROOT / "build_submission"
STAGE_DIR = BUILD_ROOT / "HydroNexus_CREST_M08"
ZIP_PATH = REPO_ROOT / "HydroNexus_CREST_M08_Submission.zip"

INCLUDE_DIRS = [
    "river_forecasting",
    "ui",
    "scripts",
    "data",
    "report_figures",
    "qgis_exports",
    "docs",
]
INCLUDE_FILES = [
    "README.md",
    "requirements.txt",
    "config.json",
]

EXCLUDED_NAMES = {
    "AGENTS.md",
    "CLAUDE.md",
    "GEMINI.md",
    ".git",
    ".gitignore",
    ".venv",
    "venv",
    "env",
    "__pycache__",
    ".pytest_cache",
    ".agent",
    ".agents",
    ".cursor",
    ".vscode",
    ".idea",
    ".antigravity",
    ".DS_Store",
    "Thumbs.db",
    "gis_cache",
    "live_mosdac_cache.json",
    "package_submission.py",
    "build_submission",
    "logs",
}


def _ignore_filter(dirpath: str, names: list[str]) -> set[str]:
    ignored: set[str] = set()
    for name in names:
        if name in EXCLUDED_NAMES or name.startswith(".") or name.endswith(".pyc") or name.startswith(".env"):
            ignored.add(name)
    return ignored


def _verify_clean_tree(root: Path) -> None:
    for p in root.rglob("*"):
        if p.name in EXCLUDED_NAMES or p.name.startswith(".") or p.suffix == ".pyc":
            raise AssertionError(f"Forbidden artifact found in staging tree: {p}")


def main() -> None:
    if BUILD_ROOT.exists():
        shutil.rmtree(BUILD_ROOT)
    if ZIP_PATH.exists():
        ZIP_PATH.unlink()

    STAGE_DIR.mkdir(parents=True, exist_ok=True)

    for rel_dir in INCLUDE_DIRS:
        src = REPO_ROOT / rel_dir
        if src.exists():
            shutil.copytree(src, STAGE_DIR / rel_dir, ignore=_ignore_filter)

    for rel_file in INCLUDE_FILES:
        src = REPO_ROOT / rel_file
        if src.exists():
            shutil.copy2(src, STAGE_DIR / rel_file)

    _verify_clean_tree(STAGE_DIR)
    print("Verified: AGENTS.md and all hidden/env/cache artifacts are absent from staging tree.")

    # Standalone verification inside staged directory (without writing .pyc/__pycache__)
    clean_env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    print("\nRunning verify_ui_numbers.py inside staged bundle...")
    subprocess.run(
        [sys.executable, "-B", "scripts/verify_ui_numbers.py"],
        cwd=str(STAGE_DIR),
        env=clean_env,
        check=True,
    )

    print("Running pytest inside staged bundle...")
    tmp_base = BUILD_ROOT / "_pytest_tmp"
    subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "pytest",
            "river_forecasting/tests/test_crest_m08.py",
            "river_forecasting/tests/test_research_dashboard_data.py",
            "-q",
            f"--basetemp={tmp_base}",
            "-p",
            "no:cacheprovider",
        ],
        cwd=str(STAGE_DIR),
        env=clean_env,
        check=True,
    )

    _verify_clean_tree(STAGE_DIR)

    print(f"\nCreating {ZIP_PATH.name}...")
    with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for file_path in sorted(STAGE_DIR.rglob("*")):
            if file_path.is_file():
                arcname = file_path.relative_to(BUILD_ROOT).as_posix()
                zf.write(file_path, arcname)

    shutil.rmtree(BUILD_ROOT)
    size_mb = ZIP_PATH.stat().st_size / (1024 * 1024)

    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        names = zf.namelist()

    print(f"Created {ZIP_PATH} ({size_mb:.2f} MB, {len(names)} files)")
    print("\n--- ZIP FILE LIST ---")
    for n in names:
        print(n)


if __name__ == "__main__":
    main()
