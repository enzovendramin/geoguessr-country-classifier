"""Stage 3a: build the index  image id -> (shard, byte offset, size)  for the manifest images.

Reads only the table of contents (central directory) of each of the 103 OSV-5M zips on the
Hugging Face Hub, a few MB each, never the images. Only rows for images listed in the
manifests are kept, so the index stays small; re-run it if the manifests change.

Output: data/index/shard_index.parquet

Usage:  python scripts/build_shard_index.py
"""

from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
from tqdm import tqdm

from geoguessr_classifier.config import load_config, project_path
from geoguessr_classifier.osv5m import list_shards, read_shard_index

MANIFESTS = {"train": ["train_master.csv", "val.csv"], "test": ["test.csv"]}


def main() -> None:
    cfg = load_config("data")
    mdir = project_path(cfg["paths"]["manifests_dir"])
    out_dir = project_path(cfg["paths"]["index_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    tables = []
    for split, files in MANIFESTS.items():
        wanted = set(pd.concat([pd.read_csv(mdir / f, usecols=["id"], dtype=str) for f in files])["id"])
        shards = list_shards(split)
        print(f"{split}: {len(wanted):,} manifest images, {len(shards)} shards")

        rows, total_entries = [], 0
        with ThreadPoolExecutor(max_workers=8) as pool:
            futures = [pool.submit(read_shard_index, s) for s in shards]
            for future in tqdm(as_completed(futures), total=len(futures), desc=f"index {split}"):
                shard_rows = future.result()
                total_entries += len(shard_rows)
                rows.extend(r for r in shard_rows if r["id"] in wanted)

        table = pd.DataFrame(rows)
        if table["id"].duplicated().any():
            raise ValueError(f"{split}: an image id appears in more than one shard")
        missing = wanted - set(table["id"])
        print(f"  {total_entries:,} images in the zips | found {len(table):,} of {len(wanted):,} wanted"
              f" | missing {len(missing)} | spread over {table['shard'].nunique()} shards")
        if missing:
            raise ValueError(f"{split}: {len(missing)} manifest images not found in the zips, e.g. {sorted(missing)[:5]}")
        tables.append(table.assign(split=split))

    index = pd.concat(tables, ignore_index=True)
    index.to_parquet(out_dir / "shard_index.parquet", index=False)
    print(f"\nIndex written: {len(index):,} rows -> {out_dir / 'shard_index.parquet'}")
    print("Compression types:", index["compression"].value_counts().to_dict())


if __name__ == "__main__":
    main()
