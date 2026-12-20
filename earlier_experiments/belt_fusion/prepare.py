"""Convert ASD3DP front-channel audio and printer state into matched examples."""
import argparse
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal

FEATURES = ["command_mean", "command_std", "x_travel_rate", "y_travel_rate", "xy_path_rate"]
SID = "release_session_id"
TIME = "release_time_seconds"
STATE = ["gcode_move_speed", "toolhead_x", "toolhead_y"]
# One healthy run and three abnormal runs in each block. Block 0 is the slow profile.
BLOCKS = [(16, 29, 30, 31), (17, 20, 21, 22), (18, 23, 24, 25), (19, 26, 27, 28)]
BLOCK_ID = {f"asd3dp_s{n:04d}": i for i, block in enumerate(BLOCKS) for n in block}


def one_file(paths, description):
    matches = [p for p in paths if not p.name.startswith("._")]
    if len(matches) != 1:
        raise ValueError(f"Expected one {description}, found {len(matches)}. Check the extraction folder.")
    return matches[0]


def manifest(root):
    path = one_file(root.rglob("event_clean_manifest.csv"), "event_clean_manifest.csv")
    df = pd.read_csv(path, keep_default_na=False)
    required = {SID, "clip_uid", "channel", "clip_start_seconds", "clip_end_seconds",
                "protocol_axis", "benchmark_label", "fault_mode", "clip_audio_file"}
    if missing := required.difference(df.columns):
        raise KeyError(f"Missing columns in {path}: {missing}. Use release v0.4.3.")
    df = df.loc[(df.channel == "ch2") & df[SID].isin(BLOCK_ID)].copy()
    if df.clip_uid.duplicated().any() or set(df[SID]) != set(BLOCK_ID):
        raise ValueError("Check ch2 clip uniqueness and presence of sessions 16 through 31.")
    df["block"] = df[SID].map(BLOCK_ID)
    df["label"] = df.benchmark_label.map({"normal": 0, "anomaly": 1})
    for sid, group in df.groupby(SID):
        fault = int(sid[-4:]) >= 20
        speed = "slow" if BLOCK_ID[sid] == 0 else "fast"
        axis = ("belt_" if fault else "motion_") + speed + "_no_filament"
        mode = "belt_tension_abnormal" if fault else "none"
        if not (group.protocol_axis.eq(axis) & group.label.eq(int(fault)) & group.fault_mode.eq(mode)).all():
            raise ValueError(f"Unexpected protocol or labels for {sid}. Check the release.")
    if df.label.value_counts().to_dict() != {0: 687, 1: 2352}:
        raise ValueError(f"Unexpected clip counts: {df.label.value_counts().to_dict()}")
    if not np.allclose(df.clip_end_seconds - df.clip_start_seconds, 10):
        raise ValueError("Expected 10 s intervals.")
    return df.sort_values([SID, "clip_start_seconds"]).reset_index(drop=True)


def motion_features(telemetry, starts, *, session=None, allow_partial=False):
    """Sample the latest reported state at 20 Hz, using only observations before clip end."""
    if missing := set([TIME, *STATE]).difference(telemetry.columns):
        raise KeyError(f"Missing telemetry columns {missing}. Available: {list(telemetry.columns)}")
    t = telemetry[[TIME, *STATE]].apply(pd.to_numeric, errors="coerce")
    t = t.replace([np.inf, -np.inf], np.nan)
    t = t.dropna(subset=[TIME]).sort_values(TIME, kind="stable")
    if t.empty:
        raise ValueError(f"{session}: no usable {TIME} timestamps. Check the telemetry CSV.")
    starts = np.asarray(starts, dtype=float)
    stamps = t[TIME].to_numpy(dtype=float)
    if not np.isfinite(starts).all():
        raise ValueError(f"{session}: invalid clip start times.")
    # Klipper status rows are sparse updates. Carry state forward, never backward.
    t[STATE] = t[STATE].ffill()
    times = starts[:, None] + np.arange(200) / 20
    index = np.searchsorted(stamps, times, side="right") - 1
    # Never use index -1 for samples before the first update: it reads the session's last row.
    # After logging ends, do not extend the last known state over unobserved audio.
    covered = (index >= 0) & (times <= stamps[-1])
    if allow_partial and not covered.any():
        raise ValueError(f"{session}: no overlap between audio and telemetry. Check timestamps.")
    values = np.full((*times.shape, len(STATE)), np.nan)
    values[covered] = t[STATE].to_numpy(dtype=float)[index[covered]]
    cmd, x, y = values.transpose(2, 0, 1)
    dx, dy = np.diff(x), np.diff(y)
    if allow_partial:
        # A late first update can leave one or two of the 200 samples missing.
        # Use observed states only. Never connect positions across a missing interval.
        valid = np.isfinite(cmd).sum(axis=1) >= 180
        features = np.full((len(starts), len(FEATURES)), np.nan)
        features[valid, 0] = np.nanmean(cmd[valid], axis=1)
        features[valid, 1] = np.nanstd(cmd[valid], axis=1)
        for column, distance in enumerate((abs(dx), abs(dy), np.hypot(dx, dy)), start=2):
            valid = np.isfinite(distance).sum(axis=1) >= 180
            features[valid, column] = np.nansum(distance[valid], axis=1) / 10
    else:
        # Keep the original binary model's full-window feature convention.
        features = np.column_stack([cmd.mean(1), cmd.std(1), abs(dx).sum(1) / 10,
                                    abs(dy).sum(1) / 10, np.hypot(dx, dy).sum(1) / 10])
    if session is not None:
        print(f"{session} | clips {starts.min():.2f} to {starts.max()+10:.2f} s"
              f" | telemetry {stamps[0]:.3f} to {stamps[-1]:.3f} s"
              f" | outside logging range: {(~covered.all(axis=1)).sum()}/{len(starts)}"
              f" | clips with missing features: {np.isnan(features).any(axis=1).sum()}")
    return features


def attach_motion(df, folder, *, allow_partial=False):
    df = df.copy()
    df[FEATURES] = np.nan
    for sid, group in df.groupby(SID):
        telemetry = pd.read_csv(folder / f"{sid}.csv", low_memory=False)
        df.loc[group.index, FEATURES] = motion_features(
            telemetry, group.clip_start_seconds.to_numpy(), session=sid, allow_partial=allow_partial
        )
    missing = df[FEATURES].isna().groupby(df[SID])
    bad_fraction = missing.mean()
    if allow_partial:
        # A single incomplete clip in a very short session can exceed 10%.
        # Keep it for all models and fill missing entries only after splitting.
        isolated = (bad_fraction > .1) & (missing.sum() == 1)
        for sid in isolated.index[isolated.any(axis=1)]:
            print(f"{sid}: one incomplete clip. Missing values will use training-fold medians.")
        bad_fraction = bad_fraction.mask(isolated, 0.0)
    bad_fraction = bad_fraction.loc[(bad_fraction > .1).any(axis=1)]
    if not bad_fraction.empty:
        raise ValueError("Over 10% missing for a feature in at least one session. "
                         "Review the time ranges above and these missing fractions:\n"
                         + bad_fraction.to_string())
    if (df[FEATURES].std() < 1e-8).all():
        raise ValueError("No motion variation. Verify telemetry.")
    return df


@lru_cache(maxsize=1)
def mel_bank():
    # 64 triangular filters between 40 and 7,800 Hz, on an evenly spaced Mel scale.
    bounds = 2595 * np.log10(1 + np.array([40., 7800.]) / 700)
    points = 700 * (10 ** (np.linspace(*bounds, 66) / 2595) - 1)
    bins = np.fft.rfftfreq(512, 1 / 16000)[None, :]
    left, centre, right = (v[:, None] for v in (points[:-2], points[1:-1], points[2:]))
    weights = np.maximum(0, np.minimum((bins-left)/(centre-left), (right-bins)/(right-centre)))
    return (weights / weights.sum(1, keepdims=True)).astype("float32")


def spectrogram(path):
    import soundfile as sf

    x, rate = sf.read(path, dtype="float32")
    if x.ndim != 1 or rate != 48000 or len(x) != 10 * rate or not np.isfinite(x).all():
        raise ValueError(f"Expected a mono, 48 kHz, ten-second recording: {path}")
    x = signal.resample_poly(x, 1, 3)
    _, _, z = signal.stft(x, fs=16000, nperseg=400, noverlap=240, nfft=512,
                          window="hann", boundary="zeros", padded=True)
    power = mel_bank() @ np.square(np.abs(z[:, :1000]))
    # Average four 10 ms power frames to keep the CNN small.
    return 10 * np.log10(power.reshape(64, 250, 4).mean(2) + 1e-12)


def prepare(root, check=False):
    df = manifest(root)
    folder = one_file(root.rglob("telemetry_sync/by_session"), "telemetry_sync/by_session folder")
    df = attach_motion(df, folder)
    print(df.groupby([SID, "block", "protocol_axis", "label"]).size().to_string())
    print(df[FEATURES].describe().round(2).to_string())
    cache = Path("cache")
    cache.mkdir(exist_ok=True)
    cols = ["clip_uid", SID, "block", "label", "clip_start_seconds", "clip_audio_file", *FEATURES]
    df[cols].to_csv(cache / "audit.csv", index=False)
    missing_count = df[FEATURES].isna().any(axis=1).sum()
    print(f"Clips with incomplete motion features: {missing_count}/{len(df)}. "
          "train.py fills missing features with training-fold medians.")
    if check:
        print("Annotations passed. Expect 3,039 WAVs. Next run python download.py audio.")
        return
    wanted = {Path(p).name for p in df.clip_audio_file}
    paths = {}
    for path in root.rglob("*.wav"):
        if path.name in wanted:
            if path.name in paths:
                raise ValueError(f"Duplicate WAV: {path.name}")
            paths[path.name] = path
    if missing := wanted.difference(paths):
        raise FileNotFoundError(f"{len(missing)} files missing, e.g. {sorted(missing)[0]}. Check audio extraction.")
    if len(paths) != len(df):
        raise ValueError("Each clip must map to exactly one different WAV.")
    audio = np.empty((len(df), 64, 250), dtype="float32")
    for i, name in enumerate(df.clip_audio_file):
        audio[i] = spectrogram(paths[Path(name).name])
        if i % 200 == 0:
            print(f"Processed {i + 1} / {len(df)}", flush=True)
    tmp = cache / "features.tmp.npz"
    np.savez(tmp, audio=audio, context=df[FEATURES].to_numpy(dtype="float32"),
             y=df.label.to_numpy(dtype="int64"), session=df[SID].to_numpy(dtype=str),
             block=df.block.to_numpy(dtype="int64"), uid=df.clip_uid.to_numpy(dtype=str))
    tmp.replace(cache / "features.npz")
    print("Saved cache/features.npz. Next run python train.py.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data"))
    parser.add_argument("--check", action="store_true", help="Validate annotations before downloading audio")
    args = parser.parse_args()
    prepare(args.root, args.check)
