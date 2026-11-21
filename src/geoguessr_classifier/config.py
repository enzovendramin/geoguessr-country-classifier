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


def apply_override(cfg: dict, assignment: str) -> None:
    """Apply one --set option, e.g. 'training.learning_rate=0.003' or 'model.channels=[32,64,128]'."""
    if "=" not in assignment:
        raise ValueError(f"--set expects section.option=value, got {assignment!r}")
    key, value = assignment.split("=", 1)
    *sections, option = key.split(".")
    node = cfg
    for section in sections:
        node = node.setdefault(section, {})
    node[option] = yaml.safe_load(value)  # "0.003" -> float, "false" -> bool, "[32,64]" -> list


def check_options(cfg: dict, allowed: dict[str, set[str]], top_level: set[str]) -> None:
    """Reject unknown sections and options, so a saved config always describes the actual run."""
    unknown = set(cfg) - top_level - set(allowed)
    if unknown:
        raise ValueError(f"unknown config sections: {sorted(unknown)}")
    for section, options in allowed.items():
        unknown = set(cfg.get(section, {})) - options
        if unknown:
            raise ValueError(f"unknown options in '{section}': {sorted(unknown)}")


def new_run_dir(name: str) -> Path:
    """Create outputs/runs/<date>_<name>; if it already exists, add _2, _3... (never overwrite)."""
    base = project_path("outputs/runs")
    run_dir, k = base / f"{date.today().isoformat()}_{name}", 2
    while run_dir.exists():
        run_dir, k = base / f"{date.today().isoformat()}_{name}_{k}", k + 1
    run_dir.mkdir(parents=True)
    return run_dir
