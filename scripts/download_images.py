"""Stage 3b: download the images listed in one or more manifests into data/images/<id>.jpg.

One HTTP range request per image: only the image's own bytes travel, never whole zips.
Images already on disk with the right size are skipped, so an interrupted run can simply
be restarted. Every image is fully decoded with PIL before being saved, so corrupt files
never reach the disk.

Usage examples:
  python scripts/download_images.py train_p0 val test
  python scripts/download_images.py train_p1 --workers 16
"""

import argparse
import io
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
from PIL import Image
from tqdm import tqdm

from geoguessr_classifier.config import load_config, project_path
from geoguessr_classifier.osv5m import ShardReader


def check_image(data: bytes) -> None:
    """Raise if the bytes are not a fully decodable image."""
    with Image.open(io.BytesIO(data)) as image:
        image.load()


def save(path, data: bytes) -> None:
    """Write atomically: a crash never leaves a half-written .jpg behind."""
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def download(rows: pd.DataFrame, images_dir, workers: int) -> tuple[list, int]:
    local = threading.local()
    readers = []

    def work(row):
        if not hasattr(local, "reader"):
            local.reader = ShardReader()
            readers.append(local.reader)
        data = local.reader.fetch(row)
        check_image(data)
        save(images_dir / f"{row.id}.jpg", data)

    failures = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(work, row): row.id for row in rows.itertuples(index=False)}
        for future in tqdm(as_completed(futures), total=len(futures), desc="download", mininterval=5):
            if future.exception() is not None:
                failures.append((futures[future], repr(future.exception())))
    return failures, sum(r.bytes_transferred for r in readers)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("manifests", nargs="+", help="manifest names, e.g. train_p0 val test")
    parser.add_argument("--workers", type=int, default=16, help="parallel requests")
    args = parser.parse_args()

    cfg = load_config("data")
    mdir = project_path(cfg["paths"]["manifests_dir"])
    images_dir = project_path(cfg["paths"]["images_dir"])
    images_dir.mkdir(parents=True, exist_ok=True)
    index = pd.read_parquet(project_path(cfg["paths"]["index_dir"]) / "shard_index.parquet")

    ids = set()
    for name in args.manifests:
        ids |= set(pd.read_csv(mdir / f"{name}.csv", usecols=["id"], dtype=str)["id"])
    rows = index[index["id"].isin(ids)]
    if len(rows) != len(ids):
        print(f"{len(ids) - len(rows)} ids are missing from the index: re-run build_shard_index.py")
        return 1

    def already_ok(image_id: str, size: int) -> bool:
        path = images_dir / f"{image_id}.jpg"
        return path.exists() and path.stat().st_size == size
    done = pd.Series([already_ok(i, s) for i, s in zip(rows["id"], rows["size"])], index=rows.index)
    todo = rows[~done]
    print(f"{len(ids):,} images requested | {done.sum():,} already on disk | {len(todo):,} to download "
          f"(~{todo['size'].sum() / 1024**2:.0f} MB)")

    start = time.time()
    failures, transferred = download(todo, images_dir, args.workers)
    elapsed = time.time() - start

    print(f"\nDone in {elapsed / 60:.1f} min | transferred {transferred / 1024**2:.0f} MB | "
          f"{len(todo) - len(failures):,} saved | {len(failures)} failed")
    for image_id, error in failures[:10]:
        print(f"  failed {image_id}: {error}")
    if failures:
        print("Re-run the same command to retry the failed images.")
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
