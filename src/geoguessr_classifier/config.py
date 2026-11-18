"""Load project configuration and resolve paths relative to the project root."""

from datetime import date
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_config(name: str = "data") -> dict:
    """Read configs/<name>.yaml and return it as a dict."""
    with open(PROJECT_ROOT / "configs" / f"{name}.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_country_codes() -> list[str]:
    """Return the ISO codes of the project countries, in the order of configs/countries.yaml."""
    return [c["code"] for c in load_config("countries")["countries"]]


def project_path(relative: str) -> Path:
    """Turn a path from the config (e.g. 'data/raw') into an absolute path."""
    return PROJECT_ROOT / relative


def new_run_dir(name: str) -> Path:
    """Create outputs/runs/<date>_<name>; if it already exists, add _2, _3... (never overwrite)."""
    base = project_path("outputs/runs")
    run_dir, k = base / f"{date.today().isoformat()}_{name}", 2
    while run_dir.exists():
        run_dir, k = base / f"{date.today().isoformat()}_{name}_{k}", k + 1
    run_dir.mkdir(parents=True)
    return run_dir
