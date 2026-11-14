"""Stage 0 check: verify that the Python environment, GPU and data folders are ready.

Usage:  python scripts/check_environment.py
"""

import importlib
import shutil
import sys

REQUIRED_PACKAGES = [
    "torch", "torchvision", "numpy", "pandas", "PIL", "yaml",
    "sklearn", "matplotlib", "tqdm", "huggingface_hub",
]


def main() -> int:
    ok = True
    print(f"Python {sys.version.split()[0]}  ({sys.executable})")

    for name in REQUIRED_PACKAGES:
        try:
            module = importlib.import_module(name)
            print(f"  [ok] {name} {getattr(module, '__version__', '')}")
        except ImportError:
            print(f"  [MISSING] {name}")
            ok = False

    import torch
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        print(f"GPU: {props.name}, {props.total_memory / 1024**3:.1f} GB")
    else:
        print("GPU: not available (training will run on CPU)")

    from geoguessr_classifier.config import load_config, project_path
    cfg = load_config("data")
    raw_dir = project_path(cfg["paths"]["raw_dir"])
    for csv_name in ["train.csv", "test.csv"]:
        path = raw_dir / csv_name
        if path.exists():
            print(f"  [ok] {path.relative_to(project_path('.'))} ({path.stat().st_size / 1024**2:.0f} MB)")
        else:
            print(f"  [MISSING] {path}")
            ok = False

    free_gb = shutil.disk_usage(project_path(".")).free / 1024**3
    print(f"Free disk space: {free_gb:.1f} GB")

    print("\nEnvironment OK" if ok else "\nEnvironment has problems (see above)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
