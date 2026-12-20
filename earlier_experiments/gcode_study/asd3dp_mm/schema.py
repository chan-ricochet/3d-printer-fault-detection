"""Find the columns this code needs in the released annotation files.

The repository documents row grain and identifiers but not every column of the
timed G-code, fault-interval and telemetry tables. This module inspects the
files, guesses each needed column from its name and contents, and writes the
result to work/checks/schema_resolved.json. Any guess can be overridden in the
`schema:` section of the config. Later stages refuse to run while a required
column is unresolved.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .config import Paths

SESSION_COLS = ("release_session_id", "session_id", "session")

# Each entry: list of regexes tried in order against lower-case column names.
TIME_PATTERNS = [r"^release_t(ime)?(_s|_sec|_seconds)?$", r"release.*(time|_s$|sec)",
                 r"^audio_t(ime)?(_s|_sec|_seconds)?$", r"audio.*(time|sec)",
                 r"^t(_s|_sec)?$", r"^time(_s|_sec|_seconds)?$", r"timestamp"]
START_PATTERNS = [r"release.*start", r"start.*release", r"audio.*start", r"start.*(_s|sec)",
                  r"^start$", r"start"]
END_PATTERNS = [r"release.*end", r"end.*release", r"audio.*end", r"end.*(_s|sec)",
                r"^end$", r"(?<!s)end"]
TELEMETRY_SPEED_PATTERNS = [r"live_velocity", r"velocity", r"toolhead.*speed", r"speed"]


def _match(columns: list[str], patterns: list[str], exclude: tuple[str, ...] = ()) -> str | None:
    lowered = {c: c.lower() for c in columns}
    for pat in patterns:
        hits = [c for c, l in lowered.items() if re.search(pat, l) and not any(e in l for e in exclude)]
        if hits:
            return hits[0]
    return None


def _session_col(columns: list[str]) -> str | None:
    for c in SESSION_COLS:
        if c in columns:
            return c
    return None


def _gcode_line_col(df: pd.DataFrame) -> str | None:
    """Prefer complete move lines over columns containing only G1/G0 opcodes."""
    best, best_frac = None, 0.0
    pat = re.compile(r"^\s*G0?[0123]\s+.*[XYZEF]\s*[-+.\d]", re.I)
    for c in df.columns:
        if pd.api.types.is_numeric_dtype(df[c]):
            continue
        vals = df[c].dropna().astype(str)
        if len(vals) == 0:
            continue
        frac = vals.str.match(pat).sum() / max(len(df), 1)
        if frac > best_frac:
            best, best_frac = c, frac
    return best if best_frac > 0 else None


def _numeric_time_col(df: pd.DataFrame, patterns: list[str]) -> str | None:
    col = _match(list(df.columns), patterns, exclude=("offset", "delta", "duration"))
    if col is not None and pd.api.types.is_numeric_dtype(df[col]):
        return col
    for c in df.columns:  # fall back to any monotone numeric column with "time" in it
        if "time" in c.lower() and pd.api.types.is_numeric_dtype(df[c]):
            return c
    return None


def first_session_file(folder: Path) -> Path | None:
    files = sorted(folder.glob("*.csv")) if folder.is_dir() else []
    return files[0] if files else None


def resolve(paths: Paths, overrides: dict | None = None) -> dict:
    overrides = overrides or {}
    ann = paths.ann
    out: dict = {"files": {}, "columns": {}, "unresolved": [], "notes": []}

    def put(key: str, value, required: bool = True):
        value = overrides.get(key, value)
        out["columns"][key] = value
        if value is None and required:
            out["unresolved"].append(key)

    # Timed G-code (intended commands in release-audio time).
    gdir = ann / "session" / "audio_gcode_sync_full" / "by_session"
    gfile = first_session_file(gdir)
    out["files"]["gcode_timed_dir"] = str(gdir)
    if gfile is None:
        out["unresolved"] += ["gcode_time", "gcode_line"]
        out["notes"].append(f"no timed G-code files found in {gdir}")
    else:
        g = pd.read_csv(gfile, nrows=5000, low_memory=False)
        out["files"]["gcode_timed_example"] = str(gfile)
        out["gcode_timed_columns"] = list(g.columns)
        put("gcode_time", _numeric_time_col(g, TIME_PATTERNS))
        put("gcode_line", _gcode_line_col(g))

    # Fault-active intervals.
    ffile = ann / "session" / "fault_active_intervals.csv"
    out["files"]["fault_intervals"] = str(ffile)
    if ffile.is_file():
        f = pd.read_csv(ffile, nrows=5000)
        out["fault_interval_columns"] = list(f.columns)
        put("fault_session", _session_col(list(f.columns)))
        put("fault_start", _match(list(f.columns), START_PATTERNS))
        put("fault_end", _match(list(f.columns), END_PATTERNS, exclude=("start",)))
    else:
        out["notes"].append("fault_active_intervals.csv missing; anomaly windows inherit clip labels")
        for k in ("fault_session", "fault_start", "fault_end"):
            put(k, None, required=False)

    # Optional telemetry speed, only used for the G-code vs telemetry agreement check.
    tdir = ann / "session" / "telemetry_sync" / "by_session"
    tfile = first_session_file(tdir)
    out["files"]["telemetry_dir"] = str(tdir)
    if tfile is not None:
        t = pd.read_csv(tfile, nrows=5000, low_memory=False)
        out["telemetry_columns"] = list(t.columns)
        put("telemetry_time", _numeric_time_col(t, TIME_PATTERNS), required=False)
        sp = _match(list(t.columns), TELEMETRY_SPEED_PATTERNS)
        put("telemetry_speed", sp if sp and pd.api.types.is_numeric_dtype(t[sp]) else None,
            required=False)
    return out


def write_resolved(paths: Paths, resolved: dict) -> Path:
    path = paths.checks / "schema_resolved.json"
    path.write_text(json.dumps(resolved, indent=2))
    return path


def load_resolved(paths: Paths) -> dict:
    path = paths.checks / "schema_resolved.json"
    if not path.is_file():
        raise FileNotFoundError("run `python -m asd3dp_mm schema` first")
    resolved = json.loads(path.read_text())
    if resolved["unresolved"]:
        raise RuntimeError(
            f"unresolved columns {resolved['unresolved']}: set them under `schema:` in the config "
            f"(see {path}) and rerun the schema stage")
    return resolved


def gcode_group_hashes(paths: Paths) -> dict[str, str]:
    """Session -> first 8 hex characters of the SHA-256 of its source G-code file."""
    import hashlib
    out = {}
    for f in sorted((paths.ann / "session" / "gcode" / "files").glob("*.gcode")):
        out[f.stem] = hashlib.sha256(f.read_bytes()).hexdigest()[:8]
    return out
