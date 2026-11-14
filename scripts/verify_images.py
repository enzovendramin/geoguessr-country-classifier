"""Stage 3 check: verify that every image of the given manifests is on disk and readable.

For each image: the file exists, its size matches the zip index, and PIL can fully decode it.
Also reports image resolutions, so later stages know what sizes to expect.

Usage:  python scripts/verify_images.py train_p0 val test
"""

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
from PIL import Image

from geoguessr_classifier.config import load_config, project_path


def inspect(path, expected_size: int) -> tuple[str, tuple | None]:
    if not path.exists():
        return "missing", None
    if path.stat().st_size != expected_size:
        return "wrong size", None
    try:
        with Image.open(path) as image:
            image.load()
            return "ok", (image.size, image.mode)
    except Exception:  # noqa: BLE001
        return "unreadable", None


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("manifests", nargs="+")
    args = parser.parse_args()

    cfg = load_config("data")
    mdir = project_path(cfg["paths"]["manifests_dir"])
    images_dir = project_path(cfg["paths"]["images_dir"])
    sizes = pd.read_parquet(project_path(cfg["paths"]["index_dir"]) / "shard_index.parquet",
                            columns=["id", "size"]).set_index("id")["size"]

    all_ok = True
    for name in args.manifests:
        manifest = pd.read_csv(mdir / f"{name}.csv", usecols=["id", "country"], dtype=str, keep_default_na=False)
        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(lambda i: inspect(images_dir / f"{i}.jpg", int(sizes[i])), manifest["id"]))
        status = pd.Series([r[0] for r in results], index=manifest.index)
        ok = status == "ok"
        dims = pd.Series([f"{r[1][0][0]}x{r[1][0][1]} {r[1][1]}" for r in results if r[1]])
        print(f"{name}: {ok.sum():,}/{len(manifest):,} ok | problems: {status[~ok].value_counts().to_dict() or 'none'}")
        print(f"  countries: {manifest.loc[ok, 'country'].nunique()} | "
              f"most common resolutions: {dims.value_counts().head(4).to_dict()}")
        all_ok &= bool(ok.all())

    total_mb = sum(p.stat().st_size for p in images_dir.glob("*.jpg")) / 1024**2
    print(f"\nImages folder: {total_mb:.0f} MB")
    print("ALL IMAGES OK" if all_ok else "SOME IMAGES HAVE PROBLEMS (re-run download_images.py)")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
