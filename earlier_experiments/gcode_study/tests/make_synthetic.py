"""Build a tiny fake ASD3DP release to test the whole pipeline without the real data.

The sound is generated from the commands: a motor tone whose pitch follows the
commanded feed, loudness that rises with speed, and extra noise while extruding.
Faults:
  belt      (matched G-code) motor tone at the wrong pitch ratio for the current
            feed: plausible for *some* speed, so audio-only struggles while a
            context-aware model should catch it;
  extruder  (matched G-code) extrusion noise missing while extrusion is commanded;
  collision (its own G-code) loud clicks.
`--lag` delays the audio relative to the commands to test the alignment checks.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

SR = 48000


def make_gcode(rng, n_moves=3000, fast=False):
    lines = ["G90", "M83", "G1 Z0.2 F600"]
    x, y = 50.0, 50.0
    for i in range(n_moves):
        r = rng.random()
        if r < 0.06:
            lines.append("G1 E-0.8 F2400"); lines.append("G1 E0.8 F2400"); continue
        feed = rng.choice([30, 60, 90, 150, 200] if fast else [20, 40, 60, 90]) * 60
        nx = float(np.clip(x + rng.normal(0, 25), 5, 115)); ny = float(np.clip(y + rng.normal(0, 25), 5, 115))
        extrude = rng.random() < 0.7
        e = f" E{np.hypot(nx - x, ny - y) * 0.03:.4f}" if extrude else ""
        lines.append(f"G1 X{nx:.2f} Y{ny:.2f}{e} F{feed}")
        x, y = nx, ny
    return lines


def timed(lines):
    """Assign execution times from move length and feed (what the release approximates)."""
    t, x, y, feed, out = 5.0, 50.0, 50.0, 50.0, []
    for ln in lines:
        out.append(t)
        tok = dict((p[0], float(p[1:])) for p in ln.split()[1:])
        if "F" in tok:
            feed = tok["F"] / 60
        if ln.startswith("G1"):
            nx, ny = tok.get("X", x), tok.get("Y", y)
            d = np.hypot(nx - x, ny - y) or abs(tok.get("E", 0)) or abs(tok.get("Z", 0))
            t += d / feed
            x, y = nx, ny
    return np.array(out)


def render(times, lines, t0, dur, fault, rng, lag):
    """Audio for [t0, t0+dur) from the command timeline; audio lags commands by `lag` s."""
    n = int(dur * SR)
    tt = t0 + np.arange(n) / SR - lag
    feed = np.zeros(n); ext = np.zeros(n)
    x = y = 50.0; f = 50.0
    for i, ln in enumerate(lines[:-1]):
        tok = dict((p[0], float(p[1:])) for p in ln.split()[1:])
        if "F" in tok:
            f = tok["F"] / 60
        if not ln.startswith("G1") or ("X" not in tok and "Y" not in tok):
            continue
        a, b = times[i], times[i + 1]
        if b < tt[0] or a > tt[-1]:
            continue
        m = (tt >= a) & (tt < b)
        feed[m] = f; ext[m] = 1.0 if "E" in tok else 0.0
    ratio = 4.0 if fault != "belt" else 5.2
    phase = 2 * np.pi * np.cumsum(ratio * feed + 40) / SR
    loud = 0.02 + 0.002 * feed
    sig = loud * np.sin(phase) + 0.3 * loud * np.sin(2 * phase)
    noise = rng.normal(0, 1, n)
    if fault != "extruder":
        sig += 0.05 * ext * np.convolve(noise, np.ones(8) / 8, "same")
    sig += 0.005 * rng.normal(0, 1, n)
    if fault == "collision":
        for c in rng.choice(n, 6, replace=False):
            sig[c:c + 400] += 0.6 * np.exp(-np.arange(min(400, n - c)) / 60) * rng.normal(0, 1, min(400, n - c))
    return sig.astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--lag", type=float, default=0.0)
    ap.add_argument("--clips", type=int, default=14)
    a = ap.parse_args()
    import soundfile as sf
    out = Path(a.out)
    ann = out / "annotations"
    for d in ("clip", "session/audio_gcode_sync_full/by_session", "session/gcode/files"):
        (ann / d).mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(1)
    programs = {g: make_gcode(np.random.default_rng(seed), fast=g == "B") for g, seed in
                (("A", 11), ("B", 12), ("S", 13), ("C", 14))}
    sessions = ([(f"asd3dp_s{i:04d}", "none", "A") for i in range(1, 4)] +
                [(f"asd3dp_s{i:04d}", "none", "B") for i in range(4, 7)] +
                [("asd3dp_s0007", "none", "S")] +
                [(f"asd3dp_s{i:04d}", "belt_tension_abnormal", "B") for i in range(8, 11)] +
                [(f"asd3dp_s{i:04d}", "extruder_cogging_or_no_extrusion", "A") for i in range(11, 14)] +
                [(f"asd3dp_s{i:04d}", "toolhead_collision", "C") for i in range(14, 16)])
    rows, intervals = [], []
    for ses, fm, g in sessions:
        lines = programs[g]
        times = timed(lines) + rng.uniform(-0.002, 0.002)
        (ann / "session/gcode/files" / f"{ses}.gcode").write_text("\n".join(lines))
        pd.DataFrame({"command_index": np.arange(len(lines)), "release_time_s": times,
                      "byte_offset": np.arange(len(lines)) * 20, "raw_line": lines}).to_csv(
            ann / "session/audio_gcode_sync_full/by_session" / f"{ses}.csv", index=False)
        fault = {"none": None, "belt_tension_abnormal": "belt", "extruder_cogging_or_no_extrusion": "extruder",
                 "toolhead_collision": "collision"}[fm]
        label = "normal" if fm == "none" else "anomaly"
        cond = "normal" if fm == "none" else ("hard-anomaly" if fault == "collision" else "soft-anomaly")
        starts = 20 + 10 * np.arange(a.clips) * 3
        if fm != "none":
            intervals.append({"interval_id": f"{ses}_i0", "release_session_id": ses,
                              "release_start_s": 0.0, "release_end_s": float(times[-1])})
        for k, s in enumerate(starts):
            rel = f"clipped/audio_event_clean/{label}/{ses}_clip{k:07d}_ch2_{label}.wav"
            (out / rel).parent.mkdir(parents=True, exist_ok=True)
            sf.write(out / rel, render(times, lines, s, 10.0, fault, rng, a.lag), SR, subtype="PCM_16")
            rows.append({"clip_uid": f"{ses}_clip{k:07d}", "release_session_id": ses, "channel": "ch2",
                         "condition": cond, "fault_mode": fm, "protocol_axis": g, "speed_profile": "x",
                         "clip_audio_file": rel, "clip_start_seconds": float(s), "clip_end_seconds": float(s + 10),
                         "clip_duration_seconds": 10.0, "benchmark_label": label})
    pd.DataFrame(rows).to_csv(ann / "clip/event_clean_manifest.csv", index=False)
    (ann / "session").mkdir(exist_ok=True)
    pd.DataFrame(intervals).to_csv(ann / "session/fault_active_intervals.csv", index=False)
    print(f"synthetic release with {len(rows)} clips at {out}")


if __name__ == "__main__":
    main()
