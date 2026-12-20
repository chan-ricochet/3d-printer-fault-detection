"""Build 1 s analysis windows with audio features, command context and labels.

Windows come from the released event-clean 10 s clips of one microphone, so the
audio is exactly what the paper's baselines used. Each window gets:
  * a log-mel patch (64 mel x 59 frames at 16 kHz) plus RMS and spectral centroid,
  * the G-code context at the true alignment and at each configured time shift,
  * a label: normal, anomaly (overlaps a released fault-active interval), or
    excluded (inside an anomaly clip but outside every fault-active interval).
"""
from __future__ import annotations

import json
from math import gcd
from pathlib import Path

import numpy as np
import pandas as pd

from . import gcode as G
from .config import Paths
from .schema import gcode_group_hashes, load_resolved


def clip_table(paths: Paths, channel: str, exclude_s0037=False) -> pd.DataFrame:
    m = pd.read_csv(paths.ann / "clip" / "event_clean_manifest.csv", low_memory=False)
    m = m[m["channel"] == channel].copy()
    if exclude_s0037:
        m = m[m.release_session_id != "asd3dp_s0037"].copy()
    if "clip_duration_seconds" not in m:
        m["clip_duration_seconds"] = m["clip_end_seconds"] - m["clip_start_seconds"]
    m = m.sort_values(["release_session_id", "clip_start_seconds"]).reset_index(drop=True)
    return m


def resolve_audio(clips, release, search_root):
    """Support existing 7-Zip extractions where the audio and annotations have different parents."""
    names = clips.clip_audio_file.map(lambda p: Path(p).name)
    if names.duplicated().any():
        raise ValueError("The chosen microphone has duplicate WAV names in the manifest.")
    direct = [release / name for name in clips.clip_audio_file]
    missing = {name for name, path in zip(names, direct) if not path.is_file()}
    if missing:
        found = {}
        for path in search_root.rglob("*.wav"):
            if path.name in missing:
                if path.name in found:
                    raise ValueError(f"Multiple copies of {path.name}. Select a single data root.")
                found[path.name] = path.resolve()
        absent = missing.difference(found)
        if absent:
            raise FileNotFoundError(f"{len(absent)} WAV files missing under {search_root}, e.g. {min(absent)}")
        direct = [found.get(name, path) for name, path in zip(names, direct)]
    return direct


def fault_intervals(paths: Paths, resolved: dict) -> dict[str, np.ndarray]:
    c = resolved["columns"]
    f = paths.ann / "session" / "fault_active_intervals.csv"
    if not (c.get("fault_start") and f.is_file()):
        return {}
    df = pd.read_csv(f)
    out = {}
    for ses, d in df.groupby(c["fault_session"]):
        out[ses] = d[[c["fault_start"], c["fault_end"]]].to_numpy(float)
    return out


def _overlap(intervals: np.ndarray | None, w0: float, w1: float) -> float:
    if intervals is None or len(intervals) == 0:
        return 0.0
    return float(np.clip(np.minimum(intervals[:, 1], w1) - np.maximum(intervals[:, 0], w0), 0, None).max())


def build_windows(cfg: dict, paths: Paths) -> pd.DataFrame:
    a, lab = cfg["audio"], cfg["labels"]
    resolved = load_resolved(paths)
    clips = clip_table(paths, a["channel"], cfg.get("exclude_s0037", False))
    intervals = fault_intervals(paths, resolved) if lab["use_fault_intervals"] else {}
    groups = gcode_group_hashes(paths)
    w = a["window_s"]
    rows = []
    for ci, r in clips.iterrows():
        n = int(round(float(r["clip_duration_seconds"]) / w))
        for j in range(n):
            w0 = float(r["clip_start_seconds"]) + j * w
            if r["benchmark_label"] == "normal":
                label = "normal"
            elif not intervals:
                label = "anomaly"
            else:
                ov = _overlap(intervals.get(r["release_session_id"]), w0, w0 + w)
                label = "anomaly" if ov >= lab["min_fault_overlap_s"] else "excluded"
            rows.append({"win": len(rows), "clip_row": ci, "clip_uid": r["clip_uid"],
                         "session": r["release_session_id"], "fault_mode": r["fault_mode"],
                         "protocol_axis": r.get("protocol_axis", ""), "j": j, "t0": w0,
                         "label": label, "gcode_group": groups.get(r["release_session_id"], "na")})
    win = pd.DataFrame(rows)
    print(f"windows: {len(win)}  " + json.dumps(win.label.value_counts().to_dict()))
    return win


def _hz_to_mel(f):
    f = np.asarray(f, float)
    lin = f / (200.0 / 3)
    log = 15.0 + np.log(np.maximum(f, 1e-9) / 1000.0) / (np.log(6.4) / 27.0)
    return np.where(f >= 1000.0, log, lin)


def _mel_to_hz(m):
    m = np.asarray(m, float)
    lin = m * (200.0 / 3)
    log = 1000.0 * np.exp((np.log(6.4) / 27.0) * (m - 15.0))
    return np.where(m >= 15.0, log, lin)


def mel_filterbank(sr: int, n_fft: int, n_mels: int) -> np.ndarray:
    """Slaney mel filterbank with area normalisation (same as librosa.filters.mel defaults)."""
    fft_f = np.linspace(0, sr / 2, n_fft // 2 + 1)
    mel_f = _mel_to_hz(np.linspace(_hz_to_mel(0.0), _hz_to_mel(sr / 2), n_mels + 2))
    fdiff = np.diff(mel_f)
    ramps = mel_f[:, None] - fft_f[None, :]
    lower = -ramps[:-2] / fdiff[:-1, None]
    upper = ramps[2:] / fdiff[1:, None]
    w = np.maximum(0, np.minimum(lower, upper))
    w *= (2.0 / (mel_f[2:n_mels + 2] - mel_f[:n_mels]))[:, None]
    return w.astype(np.float32)


def load_clip_audio(path, target_sr: int) -> np.ndarray:
    import soundfile as sf
    from scipy.signal import resample_poly
    y, sr = sf.read(path, dtype="float32", always_2d=True)
    y = y.mean(axis=1)
    if sr != target_sr:
        g = gcd(sr, target_sr)
        y = resample_poly(y, target_sr // g, sr // g).astype(np.float32)
    return y


def audio_features(cfg: dict, paths: Paths, clips: pd.DataFrame, win: pd.DataFrame, device: str):
    """Log-mel patches, RMS and spectral centroid per window, plus clip loudness envelopes."""
    import torch
    a = cfg["audio"]
    sr, wn = a["target_sr"], int(a["target_sr"] * a["window_s"])
    fb = torch.from_numpy(mel_filterbank(sr, a["n_fft"], a["n_mels"])).to(device)
    freqs = torch.linspace(0, sr / 2, a["n_fft"] // 2 + 1, device=device)
    window = torch.hann_window(a["n_fft"], device=device)
    n_frames = 1 + (wn - a["n_fft"]) // a["hop"]
    n_win = len(win)
    logmel = np.zeros((n_win, a["n_mels"], n_frames), dtype=np.float16)
    rms = np.zeros(n_win, np.float32)
    centroid = np.zeros(n_win, np.float32)
    env_hop = int(sr * a["envelope_hop_s"])
    envs = {}
    by_clip = win.groupby("clip_row")["win"].apply(list)
    for k, (ci, widx) in enumerate(by_clip.items()):
        r = clips.loc[ci]
        y = load_clip_audio(paths.release / r["clip_audio_file"], sr)
        need = wn * len(widx)
        if len(y) < need:
            y = np.pad(y, (0, need - len(y)))
        nb = len(y) // env_hop
        envs[r["clip_uid"]] = np.sqrt(np.mean(y[:nb * env_hop].reshape(nb, env_hop) ** 2, axis=1))
        seg = torch.from_numpy(y[:need].reshape(len(widx), wn)).to(device)
        spec = torch.stft(seg, a["n_fft"], a["hop"], window=window, center=False,
                          return_complex=True).abs() ** 2          # [W, F, T]
        mel = torch.einsum("mf,wft->wmt", fb, spec)
        logmel[widx] = (10 * torch.log10(mel.clamp_min(1e-10))).cpu().numpy().astype(np.float16)
        rms[widx] = seg.pow(2).mean(dim=1).sqrt().cpu().numpy()
        p = spec.mean(dim=2)
        centroid[widx] = ((p * freqs).sum(1) / p.sum(1).clamp_min(1e-12)).cpu().numpy()
        if k % 500 == 0:
            print(f"audio features: clip {k}/{len(by_clip)}")
    return logmel, rms, centroid, envs


def context_features(cfg: dict, paths: Paths, win: pd.DataFrame):
    """Context arrays [n_shift, n_windows, n_features] for shift 0 then each configured shift."""
    c = cfg["context"]
    resolved = load_resolved(paths)
    col = resolved["columns"]
    gdir = paths.ann / "session" / "audio_gcode_sync_full" / "by_session"
    shifts = [0.0] + list(c["shifts_s"])
    feats = c["features"]
    ctx = np.zeros((len(shifts), len(win), len(feats)), np.float32)
    trans = np.zeros(len(win), np.float32)
    sanity = {}
    for ses, d in win.groupby("session"):
        f = gdir / f"{ses}.csv"
        if not f.is_file():
            raise FileNotFoundError(f"timed G-code missing for {ses}: {f}")
        moves = G.load_session_moves(f, col["gcode_time"], col["gcode_line"], c["min_xy_move_mm"])
        starts = d["t0"].to_numpy()
        for si, s in enumerate(shifts):
            fr = G.windows_frame(moves, starts, cfg["audio"]["window_s"], s, c["speed_change_threshold_mm_s"])
            ctx[si, d.index.to_numpy()] = fr[feats].to_numpy(np.float32)
            if si == 0:
                trans[d.index.to_numpy()] = fr["transition_count"].to_numpy(np.float32)
        sanity[ses] = {"n_moves": int(len(moves)),
                       "t_first": float(moves.t0[0]) if len(moves) else None,
                       "t_last": float(moves.t0[-1]) if len(moves) else None,
                       "window_t_min": float(starts.min()), "window_t_max": float(starts.max()),
                       "frac_windows_idle": float((ctx[0, d.index.to_numpy(), feats.index("frac_idle")] > 0.99).mean())}
        print(f"context: {ses} moves={len(moves)} idle_windows={sanity[ses]['frac_windows_idle']:.2f}")
    return ctx, trans, shifts, sanity


def build_all(cfg: dict, paths: Paths, device: str = "cpu", audio_paths=None) -> None:
    clips = clip_table(paths, cfg["audio"]["channel"], cfg.get("exclude_s0037", False))
    if audio_paths is not None:
        clips["clip_audio_file"] = [str(p.resolve()) for p in audio_paths]
    win = build_windows(cfg, paths)
    ctx, trans, shifts, sanity = context_features(cfg, paths, win)
    win["transition_count"] = trans
    logmel, rms, centroid, envs = audio_features(cfg, paths, clips, win, device)
    win["rms"], win["centroid"] = rms, centroid
    out = paths.features
    win.to_csv(out / "windows.csv", index=False)
    np.save(out / "logmel.npy", logmel)
    np.save(out / "context.npy", ctx)
    np.savez_compressed(out / "envelopes.npz", **envs)
    (out / "context_meta.json").write_text(json.dumps(
        {"features": cfg["context"]["features"], "shifts_s": shifts, "session_sanity": sanity}, indent=2))
    print(f"features written to {out}")
