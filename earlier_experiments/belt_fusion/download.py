"""Download ASD3DP v0.4.3 from Zenodo, resume interrupted transfers and extract with 7-Zip."""
import argparse
import hashlib
import json
import shutil
import subprocess
import time
from pathlib import Path
from urllib.request import Request, urlopen

RECORD = "https://zenodo.org/api/records/21313911"
ARCHIVES = Path("archives")
DATA = Path("data")
ANNOTATION = "asd3dp_annotations.7z.001"
AUDIO = [f"asd3dp_clipped.7z.{n:03d}" for n in range(1, 6)]


def fetch(entry):
    target = ARCHIVES / entry["key"]
    part = target.with_suffix(target.suffix + ".part")
    size = int(entry["size"])
    algorithm, expected = entry["checksum"].split(":")
    if target.exists() and target.stat().st_size != size:
        raise ValueError(f"Wrong size for {target}. Move the incomplete file aside and retry.")
    if not target.exists():
        for attempt in range(4):
            offset = part.stat().st_size if part.exists() else 0
            if offset == size:
                break
            headers = {"Range": f"bytes={offset}-"} if offset else {}
            try:
                request = Request(RECORD + "/files/" + target.name + "/content", headers=headers)
                with urlopen(request, timeout=120) as response:
                    if response.status == 206:
                        if not response.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
                            raise OSError("Server returned a different byte range")
                    elif response.status == 200:
                        offset = 0
                    else:
                        raise OSError(f"Unexpected status {response.status}")
                    with part.open("ab" if offset else "wb") as stream:
                        print(f"Downloading {target.name} from byte {offset:,}", flush=True)
                        while block := response.read(4 * 1024**2):
                            stream.write(block)
                            if stream.tell() // 2**27 != (stream.tell() - len(block)) // 2**27:
                                print(f"{100 * stream.tell() / size:.1f}%", flush=True)
                if part.stat().st_size == size:
                    break
            except OSError as error:
                print(error, flush=True)
                if attempt == 3 or getattr(error, "code", 0) in (401, 403, 404):
                    raise
                time.sleep(5 * (attempt + 1))
    path = target if target.exists() else part
    if path.stat().st_size != size:
        raise OSError(f"Incomplete {path}. Run this command again to resume.")
    print("Verifying", path, flush=True)
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, algorithm).hexdigest()
    if actual.lower() != expected.lower():
        raise ValueError(f"Checksum mismatch. Move {path} aside and redownload it.")
    if path == part:
        part.replace(target)


def extract(name, patterns):
    binary = shutil.which("7z") or shutil.which("7zz") or r"C:\Program Files\7-Zip\7z.exe"
    if not Path(binary).exists():
        raise FileNotFoundError("Install 7-Zip from https://www.7-zip.org/ or extract manually. See README.")
    # Only the selected microphone and sessions are needed. 7-Zip joins volumes automatically.
    command = [binary, "x", str(ARCHIVES / name), "-y", "-o" + str(DATA)]
    subprocess.run(command + ["-ir!" + pattern for pattern in patterns], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=["annotations", "audio"])
    parser.add_argument("--local", action="store_true", help="Extract manually downloaded files offline")
    args = parser.parse_args()
    ARCHIVES.mkdir(exist_ok=True)
    DATA.mkdir(exist_ok=True)
    names = [ANNOTATION] if args.group == "annotations" else AUDIO
    if not args.local:
        try:
            with urlopen(RECORD, timeout=60) as response:
                files = {f["key"]: f for f in json.load(response)["files"]}
            for name in names:
                fetch(files[name])
        except (OSError, KeyError, ValueError) as error:
            raise SystemExit(f"{error}\nSee the manual download instructions in README.md.") from error
    for name in names:
        if not (ARCHIVES / name).is_file():
            raise SystemExit(f"Missing {ARCHIVES / name}. Put all parts of this group here.")
    if args.group == "annotations":
        extract(ANNOTATION, ["event_clean_manifest.csv", "asd3dp_s*.csv",
                             "asd3dp_s*.gcode", "fault_active_intervals.csv"])
    else:
        extract(AUDIO[0], [f"asd3dp_s{n:04d}_clip*_ch2_*.wav" for n in range(16, 32)])
    print("Extraction complete. Next run python prepare.py" + (" --check" if args.group == "annotations" else ""))


if __name__ == "__main__":
    main()
