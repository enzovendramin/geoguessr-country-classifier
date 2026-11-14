"""Access to the OSV-5M image zips on the Hugging Face Hub without downloading whole zips.

How it works
------------
Each zip ends with a "central directory": a table of contents giving, for every file inside,
its name and its byte position (offset) in the zip. Reading only that table for each shard
gives an index  image id -> (shard, offset, size).  An image is then fetched with a single
HTTP range request ("send me bytes X to Y of this file"), so only its own bytes travel.

The OSV-5M zips store images without compression (checked), but deflate is handled too.
"""

import struct
import time
import zipfile
import zlib
from pathlib import PurePosixPath

import requests
from huggingface_hub import HfFileSystem, hf_hub_url

REPO_ID = "osv5m/osv5m"
REPO_PATH = f"datasets/{REPO_ID}"
LOCAL_HEADER = struct.Struct("<IHHHHHIIIHH")  # fixed 30-byte part of a zip local file header
LOCAL_HEADER_SIGNATURE = 0x04034B50
EXTRA_FIELD_SLACK = 64                         # bytes read beyond the name, for the extra field


def list_shards(split: str) -> list[str]:
    """Shard paths inside the repo, e.g. 'images/train/00.zip'."""
    fs = HfFileSystem()
    paths = sorted(fs.glob(f"{REPO_PATH}/images/{split}/*.zip"))
    return [p.removeprefix(f"{REPO_PATH}/") for p in paths]


def read_shard_index(shard: str) -> list[dict]:
    """Read the central directory of one remote zip and return one row per image."""
    fs = HfFileSystem()
    with fs.open(f"{REPO_PATH}/{shard}", "rb", block_size=1 << 20) as f:
        infos = zipfile.ZipFile(f).infolist()
    return [
        {
            "id": PurePosixPath(i.filename).stem,
            "shard": shard,
            "offset": i.header_offset,
            "compressed_size": i.compress_size,
            "size": i.file_size,
            "compression": i.compress_type,
            "name_length": len(i.filename.encode()),
        }
        for i in infos
        if i.filename.endswith(".jpg")
    ]


class ShardReader:
    """Fetches images from remote shards with HTTP range requests (one per image).

    The Hub redirects each file to a CDN address; that address is resolved once per shard
    and reused, so the Hub itself is not hit for every image. One reader per thread.
    """

    def __init__(self, max_retries: int = 5):
        self.session = requests.Session()
        self.cdn_urls: dict[str, str] = {}
        self.max_retries = max_retries
        self.bytes_transferred = 0

    def _cdn_url(self, shard: str, refresh: bool = False) -> str:
        if refresh or shard not in self.cdn_urls:
            hub_url = hf_hub_url(REPO_ID, shard, repo_type="dataset")
            response = self.session.head(hub_url, allow_redirects=True, timeout=60)
            response.raise_for_status()
            self.cdn_urls[shard] = response.url
        return self.cdn_urls[shard]

    def _get_range(self, shard: str, start: int, end: int) -> bytes:
        """Bytes [start, end) of a shard, retrying with growing waits on errors / rate limits."""
        refresh = False
        for attempt in range(self.max_retries):
            try:
                url = self._cdn_url(shard, refresh=refresh)
                response = self.session.get(url, headers={"Range": f"bytes={start}-{end - 1}"}, timeout=60)
                if response.status_code == 206:
                    self.bytes_transferred += len(response.content)
                    return response.content
                # 403: the signed CDN address expired -> resolve it again.
                refresh = response.status_code in (401, 403)
                error = f"HTTP {response.status_code}"
            except requests.RequestException as exc:
                error = repr(exc)
            time.sleep(2 ** attempt)
        raise RuntimeError(f"failed to read {shard} bytes {start}-{end}: {error}")

    def fetch(self, row) -> bytes:
        """Return the bytes of one image, given its index row (shard, offset, sizes...)."""
        start = int(row.offset)
        guess_end = start + LOCAL_HEADER.size + int(row.name_length) + EXTRA_FIELD_SLACK + int(row.compressed_size)
        buf = self._get_range(row.shard, start, guess_end)
        fields = LOCAL_HEADER.unpack(buf[:LOCAL_HEADER.size])
        if fields[0] != LOCAL_HEADER_SIGNATURE:
            raise ValueError(f"bad zip header for image {row.id}")
        name_len, extra_len = fields[-2], fields[-1]
        data_start = LOCAL_HEADER.size + name_len + extra_len
        data_end = data_start + int(row.compressed_size)
        if len(buf) < data_end:  # extra field longer than expected: fetch the rest
            buf += self._get_range(row.shard, start + len(buf), start + data_end)
        data = buf[data_start:data_end]
        if int(row.compression) == zipfile.ZIP_DEFLATED:
            data = zlib.decompress(data, -15)
        if len(data) != int(row.size):
            raise ValueError(f"size mismatch for image {row.id}")
        return data
