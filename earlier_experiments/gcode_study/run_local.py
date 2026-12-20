"""Local entry point for the ASD3DP front-channel audio and G-code experiment."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch

from asd3dp_mm import features, schema
from asd3dp_mm.checks import check_alignment
from asd3dp_mm.config import get_paths, load_config
from asd3dp_mm.evaluate import evaluate
from asd3dp_mm.gcode import load_session_moves
from asd3dp_mm.run_mm import run


def preflight(cfg, paths, data):
    resolved = schema.resolve(paths, cfg.get("schema"))
    print("Schema saved to", schema.write_resolved(paths, resolved))
    print(json.dumps(resolved["columns"], indent=2))
    if resolved["unresolved"]:
        raise ValueError(f"Set schema overrides in configs/default.yaml for {resolved['unresolved']}")
    excluded = cfg.get("exclude_s0037", False)
    clips = features.clip_table(paths, cfg["audio"]["channel"], excluded)
    sessions = set(clips.release_session_id)
    print(f"{len(clips)} clips from {len(sessions)} sessions")
    expected = (9066, 40) if excluded else (9067, 41)
    if (len(clips), len(sessions)) != expected:
        print(f"Partial or synthetic release. Expected {expected[0]} clips in {expected[1]} sessions.")
    if clips.empty or clips.clip_uid.duplicated().any() or not np.allclose(clips.clip_duration_seconds, 10):
        raise ValueError("Check channel, clip identifiers and clip lengths.")
    if not set(clips.benchmark_label).issubset({"normal", "anomaly"}):
        raise ValueError("Unexpected benchmark labels.")
    groups = schema.gcode_group_hashes(paths)
    if sessions.difference(groups):
        raise FileNotFoundError("Missing .gcode files in annotations/session/gcode/files")
    col = resolved["columns"]
    gdir = Path(resolved["files"]["gcode_timed_dir"])
    for sid in sorted(sessions):
        if not (gdir / f"{sid}.csv").is_file():
            raise FileNotFoundError(gdir / f"{sid}.csv")
    sample = load_session_moves(gdir / f"{min(sessions)}.csv", col["gcode_time"], col["gcode_line"])
    if not len(sample):
        raise ValueError("No motion parsed. Check gcode_line and gcode_time.")
    if cfg["labels"]["use_fault_intervals"]:
        intervals = features.fault_intervals(paths, resolved)
        faulty = set(clips.loc[clips.benchmark_label == "anomaly", "release_session_id"])
        if faulty.difference(intervals):
            raise ValueError("Missing fault intervals. Check annotations/session/fault_active_intervals.csv.")
        for sid in faulty:
            times = intervals[sid]
            if not np.isfinite(times).all() or np.any(times[:, 1] <= times[:, 0]):
                raise ValueError(f"Check start and end times for {sid}.")
    audio = features.resolve_audio(clips, paths.release, data)
    print("Checking WAV headers...")
    for path in audio:
        info = sf.info(str(path))
        if info.samplerate != 48000 or abs(info.duration - 10) > .01:
            raise ValueError(f"Expected a 10 s, 48 kHz WAV at {path}")
    print("Input checks passed. Check the detected time and command columns above.")
    return audio


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["check", "all", "features", "align", "run", "report"])
    parser.add_argument("--data", type=Path, default=Path("data"), help="Extracted BeltWatch data directory")
    parser.add_argument("--work", type=Path, default=Path("mm_work"))
    parser.add_argument("--config", type=Path)
    parser.add_argument("--exclude-s0037", action="store_true",
                        help="Use the historical G-code subset without the single-clip collision session")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    data = args.data.resolve()
    matches = list(data.rglob("annotations/clip/event_clean_manifest.csv"))
    if len(matches) != 1:
        raise SystemExit(f"Found {len(matches)} annotation manifests under {data}. Use --data with one extracted release.")
    cfg = load_config(args.config)
    cfg["exclude_s0037"] = args.exclude_s0037
    cfg["paths"].update(release_root=matches[0].parents[2], work_root=args.work.resolve())
    paths = get_paths(cfg)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable in this Python environment. Check your PyTorch installation.")
    print("Device:", torch.cuda.get_device_name(0) if args.device == "cuda" else "CPU")
    print("Release:", paths.release, "Work:", paths.work)
    if args.stage in ("check", "features", "all"):
        audio = preflight(cfg, paths, data)
        if args.stage == "check":
            return
        features.build_all(cfg, paths, args.device, audio)
    if args.stage in ("align", "run", "all"):
        if not check_alignment(cfg, paths):
            raise SystemExit("Alignment checks failed. See checks/04_alignment.json in the work folder.")
    if args.stage in ("run", "all"):
        run(cfg, paths, args.device)
    if args.stage in ("report", "all"):
        evaluate(cfg, paths)


if __name__ == "__main__":
    main()
