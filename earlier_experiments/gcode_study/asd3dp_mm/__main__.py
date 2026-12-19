"""Command line: python -m asd3dp_mm <stage> [--config FILE] [--device cuda]

Stages, in order:
  download     list (--list) or fetch (--include PATTERN ...) Zenodo files
  check-data   stage 1: hashes, split files, 48 kHz / 10 s clips, timed G-code present
  check-repro  stage 2: gate on the official autoencoder reproduction
  schema       find the needed columns in timed G-code / fault intervals / telemetry
  features     build 1 s windows: log-mel, G-code context (true + shifted), labels
  align        stage 4: command sanity, loudness-vs-speed lag, retraction signature, examples
  folds        print the session-disjoint folds only
  run          train and score all models under all context conditions
  report       metrics, session bootstrap, verdicts, figures, REPORT.md
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import get_paths, load_config


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="asd3dp_mm", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage")
    ap.add_argument("--config")
    ap.add_argument("--device", default=None)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--include", nargs="*", default=[])
    ap.add_argument("--dest")
    ap.add_argument("--force", action="store_true", help="run even if an earlier gate failed")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    paths = get_paths(cfg)
    device = a.device
    if device is None:
        try:
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            device = "cpu"

    def gate(stage_file: str):
        f = paths.checks / stage_file
        if f.is_file() and json.loads(f.read_text())["failed"] and not a.force:
            sys.exit(f"{stage_file} reported failures; fix them or pass --force")

    if a.stage == "download":
        from .download import download, list_files
        if a.list or not a.include:
            list_files()
        else:
            download(Path(a.dest or paths.release), a.include)
    elif a.stage == "check-data":
        from .checks import check_data
        return 0 if check_data(cfg, paths) else 1
    elif a.stage == "check-repro":
        from .checks import check_reproduction
        return 0 if check_reproduction(cfg, paths) else 1
    elif a.stage == "schema":
        from .schema import resolve, write_resolved
        res = resolve(paths, cfg.get("schema") or {})
        p = write_resolved(paths, res)
        print(json.dumps({"columns": res["columns"], "unresolved": res["unresolved"], "notes": res["notes"]}, indent=2))
        print(f"wrote {p}")
        if res["unresolved"]:
            print("Set the unresolved names under `schema:` in your config, e.g.\nschema:\n  gcode_time: <column>\n")
            return 1
    elif a.stage == "features":
        gate("01_data.json")
        from .features import build_all
        build_all(cfg, paths, device)
    elif a.stage == "align":
        from .checks import check_alignment
        return 0 if check_alignment(cfg, paths) else 1
    elif a.stage == "folds":
        from .run_mm import run
        run(cfg, paths, device, folds_only=True)
    elif a.stage == "run":
        gate("02_reproduction.json"); gate("04_alignment.json")
        from .run_mm import run
        run(cfg, paths, device)
    elif a.stage == "report":
        from .evaluate import evaluate
        evaluate(cfg, paths)
    else:
        ap.error(f"unknown stage {a.stage}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
