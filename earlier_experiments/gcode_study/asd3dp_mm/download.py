"""List and download files of the ASD3DP Zenodo record (DOI 10.5281/zenodo.21313911)."""
from __future__ import annotations

import fnmatch
import hashlib
import json
import shutil
import urllib.request
import zipfile
import tarfile
from pathlib import Path

DEFAULT_RECORD = "21313911"


def record_files(record: str = DEFAULT_RECORD) -> list[dict]:
    with urllib.request.urlopen(f"https://zenodo.org/api/records/{record}", timeout=60) as r:
        rec = json.load(r)
    print(f"record {record}: {rec['metadata']['title']} (version {rec['metadata'].get('version', '?')})")
    return rec["files"]


def list_files(record: str = DEFAULT_RECORD) -> None:
    for f in record_files(record):
        print(f"{f['size'] / 1e9:8.2f} GB  {f['key']}")


def download(dest: Path, patterns: list[str], record: str = DEFAULT_RECORD, extract: bool = True) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    files = [f for f in record_files(record) if any(fnmatch.fnmatch(f["key"], p) for p in patterns)]
    if not files:
        raise SystemExit(f"no file matches {patterns}; run `python -m asd3dp_mm download --list`")
    for f in files:
        out = dest / f["key"]
        url = f["links"]["self"]
        want = f.get("checksum", "")
        if out.is_file() and out.stat().st_size == f["size"]:
            print(f"have {out.name}")
        else:
            print(f"downloading {f['key']} ({f['size'] / 1e9:.2f} GB)")
            with urllib.request.urlopen(url, timeout=120) as r, open(out, "wb") as h:
                shutil.copyfileobj(r, h, length=1 << 24)
        if want.startswith("md5:"):
            md5 = hashlib.md5()
            with open(out, "rb") as h:
                for chunk in iter(lambda: h.read(1 << 24), b""):
                    md5.update(chunk)
            if md5.hexdigest() != want[4:]:
                raise SystemExit(f"checksum mismatch for {out}")
            print(f"md5 ok {out.name}")
        if extract and out.suffix == ".zip":
            print(f"extracting {out.name}")
            with zipfile.ZipFile(out) as z:
                z.extractall(dest)
        elif extract and (out.name.endswith(".tar.gz") or out.name.endswith(".tar") or out.name.endswith(".tgz")):
            print(f"extracting {out.name}")
            with tarfile.open(out) as t:
                t.extractall(dest, filter="data")
