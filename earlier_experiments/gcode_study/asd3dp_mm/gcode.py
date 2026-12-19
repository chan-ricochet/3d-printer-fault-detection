"""Turn the timed G-code of a session into per-window context features.

Only the commanded (intended) motion is used: feed rate, direction, extrusion,
retraction and idle time. The released command times are estimates
interpolated from byte positions, so durations are approximate.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

TYPE_IDLE, TYPE_EXTRUDE, TYPE_TRAVEL, TYPE_RETRACT, TYPE_UNRETRACT, TYPE_Z = range(6)
_TOKEN = re.compile(r"([A-Za-z])\s*([-+]?(?:\d+\.?\d*|\.\d+))")


@dataclass
class Moves:
    t0: np.ndarray      # start time (release-audio seconds)
    t1: np.ndarray      # end time
    kind: np.ndarray    # TYPE_* code
    feed: np.ndarray    # commanded feed, mm/s
    dx: np.ndarray
    dy: np.ndarray
    dz: np.ndarray
    de: np.ndarray
    dist: np.ndarray    # XY length, mm

    def __len__(self) -> int:
        return len(self.t0)


def parse_moves(times: np.ndarray, lines: list[str], min_xy: float = 0.01) -> Moves:
    """Parse G-code lines with times into motion segments.

    Handles G0/G1/G2/G3 (arc treated as its chord), G90/G91, M82/M83, G92 and
    firmware retraction G10/G11. Other commands (heating, macros) only advance time.
    """
    order = np.argsort(times, kind="stable")
    times = np.asarray(times, dtype=float)[order]
    lines = [lines[i] for i in order]
    pos = {"X": 0.0, "Y": 0.0, "Z": 0.0, "E": 0.0}
    abs_xyz, abs_e = True, False
    feed = 50.0  # mm/s until the file sets one
    rows = []
    n = len(lines)
    for i in range(n):
        raw = lines[i]
        if not isinstance(raw, str):
            continue
        code = raw.split(";", 1)[0].strip().upper()
        if not code:
            continue
        word = code.split()[0]
        params = {k.upper(): float(v) for k, v in _TOKEN.findall(code[len(word):])}
        t = times[i]
        t_next = times[i + 1] if i + 1 < n else t + 0.05
        if word == "G90":
            abs_xyz = True
            continue
        if word == "G91":
            abs_xyz = False; continue
        if word == "M82":
            abs_e = True; continue
        if word == "M83":
            abs_e = False; continue
        if word == "G92":
            for k, v in params.items():
                if k in pos:
                    pos[k] = v
            continue
        if word in ("G10", "G11"):
            kind = TYPE_RETRACT if word == "G10" else TYPE_UNRETRACT
            rows.append((t, min(t_next, t + 0.05), kind, feed, 0, 0, 0, -1.0 if word == "G10" else 1.0, 0.0))
            continue
        if word not in ("G0", "G1", "G2", "G3", "G00", "G01", "G02", "G03"):
            continue
        if "F" in params and params["F"] > 0:
            feed = params["F"] / 60.0
        d = {}
        for ax in ("X", "Y", "Z"):
            if ax in params:
                target = params[ax] if abs_xyz else pos[ax] + params[ax]
                d[ax] = target - pos[ax]
                pos[ax] = target
            else:
                d[ax] = 0.0
        if "E" in params:
            target = params["E"] if abs_e else pos["E"] + params["E"]
            de = target - pos["E"]
            pos["E"] = target
        else:
            de = 0.0
        dist = math.hypot(d["X"], d["Y"])
        if dist > min_xy:
            kind = TYPE_EXTRUDE if de > 0 else TYPE_TRAVEL
            length = dist
        elif de < 0:
            kind, length = TYPE_RETRACT, abs(de)
        elif de > 0:
            kind, length = TYPE_UNRETRACT, abs(de)
        elif abs(d["Z"]) > 0:
            kind, length = TYPE_Z, abs(d["Z"])
        else:
            continue
        nominal = max(length / max(feed, 1e-3), 0.005)
        end = min(t_next, t + 3 * nominal + 0.02)
        end = max(end, t + 1e-4)
        rows.append((t, end, kind, feed, d["X"], d["Y"], d["Z"], de, dist))
    if not rows:
        z = np.zeros(0)
        return Moves(z, z, z.astype(int), z, z, z, z, z, z)
    a = np.array(rows, dtype=float)
    return Moves(a[:, 0], a[:, 1], a[:, 2].astype(int), a[:, 3], a[:, 4], a[:, 5], a[:, 6], a[:, 7], a[:, 8])


FEATURES = ["frac_extrude", "frac_travel", "frac_retract", "frac_idle", "feed_mean", "feed_max",
            "speed_est_mean", "dfeed_max", "frac_dir_xpos", "frac_dir_xneg", "frac_dir_ypos",
            "frac_dir_yneg", "reversals", "extrusion_changes", "speed_changes", "log_n_moves",
            "z_move"]


def window_features(m: Moves, w0: float, w1: float, speed_thr: float = 20.0) -> dict:
    """Context features for one window [w0, w1) in release-audio seconds."""
    total = w1 - w0
    out = dict.fromkeys(FEATURES, 0.0)
    out["frac_idle"] = 1.0
    out["transition_count"] = 0.0
    if len(m) == 0:
        return out
    lo = max(int(np.searchsorted(m.t0, w0, side="right")) - 1, 0)
    hi = int(np.searchsorted(m.t0, w1, side="left"))
    if hi <= lo and not (m.t0[lo] < w1 and m.t1[lo] > w0):
        return out
    idx = np.arange(lo, max(hi, lo + 1))
    ov = np.clip(np.minimum(m.t1[idx], w1) - np.maximum(m.t0[idx], w0), 0, None)
    keep = ov > 0
    idx, ov = idx[keep], ov[keep]
    if len(idx) == 0:
        return out
    kind = m.kind[idx]
    xy = (kind == TYPE_EXTRUDE) | (kind == TYPE_TRAVEL)
    out["frac_extrude"] = ov[kind == TYPE_EXTRUDE].sum() / total
    out["frac_travel"] = ov[kind == TYPE_TRAVEL].sum() / total
    out["frac_retract"] = ov[(kind == TYPE_RETRACT) | (kind == TYPE_UNRETRACT)].sum() / total
    out["frac_idle"] = float(np.clip(1 - ov.sum() / total, 0, 1))
    out["log_n_moves"] = math.log1p(len(idx))
    out["z_move"] = float(np.any(kind == TYPE_Z) or np.any(np.abs(m.dz[idx]) > 0))
    if xy.any():
        f = m.feed[idx][xy]
        w = ov[xy]
        out["feed_mean"] = float(np.average(f, weights=w))
        out["feed_max"] = float(f.max())
        dur = np.maximum(m.t1[idx][xy] - m.t0[idx][xy], 1e-4)
        out["speed_est_mean"] = float(np.average(np.minimum(m.dist[idx][xy] / dur, 1000.0), weights=w))
        dx, dy = m.dx[idx][xy], m.dy[idx][xy]
        wt = w / total
        out["frac_dir_xpos"] = float(wt[dx > 1e-6].sum())
        out["frac_dir_xneg"] = float(wt[dx < -1e-6].sum())
        out["frac_dir_ypos"] = float(wt[dy > 1e-6].sum())
        out["frac_dir_yneg"] = float(wt[dy < -1e-6].sum())
        sx = np.sign(dx[np.abs(dx) > 1e-6]); sy = np.sign(dy[np.abs(dy) > 1e-6])
        out["reversals"] = float(np.sum(sx[1:] != sx[:-1]) + np.sum(sy[1:] != sy[:-1]))
        if len(f) > 1:
            df = np.abs(np.diff(f))
            out["dfeed_max"] = float(df.max())
            out["speed_changes"] = float(np.sum(df > speed_thr))
    ext = (kind == TYPE_EXTRUDE).astype(int)
    out["extrusion_changes"] = float(np.sum(ext[1:] != ext[:-1])) if len(ext) > 1 else 0.0
    out["transition_count"] = out["reversals"] + out["extrusion_changes"] + out["speed_changes"]
    return out


def windows_frame(m: Moves, starts: np.ndarray, length: float, shift: float = 0.0,
                  speed_thr: float = 20.0) -> pd.DataFrame:
    """Features for many windows; `shift` moves the command timeline relative to the audio."""
    recs = [window_features(m, s - shift, s - shift + length, speed_thr) for s in starts]
    return pd.DataFrame.from_records(recs)


def speed_series(m: Moves, t: np.ndarray) -> np.ndarray:
    """Commanded XY feed (mm/s) at each time in `t`; 0 when no XY move is active."""
    out = np.zeros(len(t))
    if len(m) == 0:
        return out
    xy = np.where((m.kind == TYPE_EXTRUDE) | (m.kind == TYPE_TRAVEL))[0]
    if len(xy) == 0:
        return out
    t0, t1, f = m.t0[xy], m.t1[xy], m.feed[xy]
    j = np.searchsorted(t0, t, side="right") - 1
    ok = (j >= 0)
    jj = np.clip(j, 0, None)
    active = ok & (t < t1[jj])
    out[active] = f[jj[active]]
    return out


def load_session_moves(path, time_col: str, line_col: str, min_xy: float = 0.01) -> Moves:
    df = pd.read_csv(path, usecols=[time_col, line_col], low_memory=False)
    df = df.dropna(subset=[time_col])
    return parse_moves(df[time_col].to_numpy(float), df[line_col].astype(str).tolist(), min_xy)
