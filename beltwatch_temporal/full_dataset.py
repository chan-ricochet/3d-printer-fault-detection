"""Evaluate the frozen temporal SSLAM + telemetry model on all ASD3DP clips."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, f1_score, precision_score, recall_score

from temporal import PrintMonitor
from telemetry import event_count

HERE = Path(__file__).resolve().parent
SID = "release_session_id"
FAULTS = ["none", "belt_tension_abnormal", "extruder_cogging_or_no_extrusion",
          "toolhead_collision"]
COUNTS = dict(zip(FAULTS, [4766, 2352, 1052, 897]))
GROUPS = [
    [1, 5, 9, 16, 29, 30, 31, 32, 34],
    [2, 6, 10, 13, 17, 20, 21, 22, 33, 35, 38],
    [3, 7, 11, 14, 18, 23, 24, 25, 36, 39, 40],
    [4, 8, 12, 15, 19, 26, 27, 28, 37, 41],
]
GROUP = {f"asd3dp_s{n:04d}": fold for fold, ids in enumerate(GROUPS) for n in ids}


def read_manifest(root):
    paths = list((root / "data").rglob("event_clean_manifest.csv"))
    if len(paths) != 1:
        raise FileNotFoundError("Expected one event_clean_manifest.csv under data/. "
                                "Extract the annotation archive first.")
    raw = pd.read_csv(paths[0], keep_default_na=False)
    cols = ["clip_uid", SID, "fault_mode", "benchmark_label",
            "clip_start_seconds", "clip_end_seconds"]
    front = raw[raw.channel.eq("ch2")].set_index("clip_uid")
    rear = raw[raw.channel.eq("ch1")].set_index("clip_uid")
    if len(front) != 9067 or front.fault_mode.value_counts().to_dict() != COUNTS:
        raise ValueError(f"Unexpected v0.4.3 front-clip counts: {front.fault_mode.value_counts().to_dict()}")
    if (not front.index.is_unique or not rear.index.is_unique
            or set(front.index) != set(rear.index)):
        raise ValueError("Check front/rear clip pairing in the official manifest.")
    rear = rear.loc[front.index]
    for col in cols[1:]:
        if not front[col].equals(rear[col]):
            raise ValueError(f"Front/rear pairing disagrees on {col}")
    df = front[cols[1:]].copy()
    df["front_file"] = front.clip_audio_file.map(lambda p: Path(p.replace("\\", "/")).name)
    df["rear_file"] = rear.clip_audio_file.map(lambda p: Path(p.replace("\\", "/")).name)
    df["fold"] = df[SID].map(GROUP)
    if (set(df[SID]) != set(GROUP) or df.fold.isna().any()
            or df.groupby(SID).fault_mode.nunique().max() != 1
            or not df.benchmark_label.eq(np.where(df.fault_mode.eq("none"), "normal", "anomaly")).all()
            or not np.isfinite(df[["clip_start_seconds", "clip_end_seconds"]]).all().all()
            or not np.allclose(df.clip_end_seconds - df.clip_start_seconds, 10)
            or df.front_file.duplicated().any() or df.rear_file.duplicated().any()
            or not df.front_file.str.contains("_ch2_", regex=False).all()
            or not df.rear_file.str.contains("_ch1_", regex=False).all()):
        raise ValueError("Check session labels, channel filenames and ten-second clip intervals.")
    df = df.sort_values([SID, "clip_start_seconds"])
    if df.duplicated([SID, "clip_start_seconds"]).any():
        raise ValueError("Repeated start time within a session")
    return df


def telemetry_counts(df, root):
    folders = list((root / "data").rglob("telemetry_sync/by_session"))
    if len(folders) != 1:
        raise FileNotFoundError("Expected one telemetry_sync/by_session folder under data/.")
    out = pd.Series(index=df.index, dtype=float, name="events")
    for session, group in df.groupby(SID):
        path = folders[0] / (session + ".csv")
        try:
            raw = pd.read_csv(path, low_memory=False)
        except (FileNotFoundError, pd.errors.EmptyDataError):
            raw = pd.DataFrame()
        out.loc[group.index] = event_count(raw, group.clip_start_seconds.to_numpy(dtype=float))
        count = int(out.loc[group.index].notna().sum())
        print(f"Telemetry {session}: {count}/{len(group)} complete clips", flush=True)
    if not out.notna().any():
        raise ValueError("No complete telemetry windows. Check the annotation extraction and columns.")
    return out


def extract_features(df, root, cache, batch, device, checkpoint):
    import torch
    from extract import SHA, digest, locate, waveform, encode, weights

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable in this PyTorch installation.")
    print("Device:", torch.cuda.get_device_name(0) if device == "cuda" else "CPU", flush=True)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    pairs = list(zip(df.rear_file, df.front_file))
    names = {name for pair in pairs for name in pair}
    if len(names) != 2 * len(df):
        raise ValueError("Expected distinct WAV files for every channel and clip")
    paths = locate(root, names, cache)
    embeddings = np.empty((len(df), 2, 6144), dtype=np.float32)
    params = None
    start = time.monotonic()
    hits = 0

    def load_params():
        for path in [checkpoint, cache / "model.safetensors",
                     HERE / "cache/model.safetensors",
                     root / "BeltWatch_Temporal/cache/model.safetensors",
                     root / "BeltWatch_SSLAM/cache/model.safetensors"]:
            if path is not None and path.is_file():
                if digest(path) != SHA:
                    raise ValueError(f"Incorrect SSLAM checkpoint checksum: {path}")
                from safetensors.torch import load_file
                return load_file(str(path), device=device)
        return weights(cache, device)

    for offset in range(0, len(df), batch):
        missing = []
        targets = []
        for pos, pair in enumerate(pairs[offset:offset + batch], start=offset):
            signature = hashlib.sha256(("sslam-v1-" + SHA).encode())
            files = [paths[name] for name in pair]
            for path in files:
                signature.update(path.name.encode())
                signature.update(digest(path).encode())
            target = cache / (signature.hexdigest() + ".npy")
            if target.exists():
                data = np.load(target, allow_pickle=False)
                if data.shape != (2, 6144) or not np.isfinite(data).all():
                    raise ValueError(f"Invalid cached embeddings: {target}. Delete this file and rerun.")
                embeddings[pos] = data
                hits += 1
            else:
                missing.append((pos, files))
                targets.append(target)
        if missing:
            if params is None:
                params = load_params()
            waves = torch.stack([waveform(path) for _, files in missing for path in files])
            data = encode(waves, params).reshape(len(missing), 2, 6144)
            if not np.isfinite(data).all():
                raise ValueError("SSLAM produced nonfinite features")
            for (pos, _), target, arr in zip(missing, targets, data):
                with target.with_suffix(".tmp").open("wb") as file:
                    np.save(file, arr)
                target.with_suffix(".tmp").replace(target)
                embeddings[pos] = arr
        done = min(offset + batch, len(df))
        if done == len(df) or offset == 0 or done // 50 > offset // 50:
            elapsed = time.monotonic() - start
            print(f"SSLAM pairs {done}/{len(df)} | cached {hits} | "
                  f"elapsed {elapsed/60:.1f} min | ETA {(len(df)-done)*elapsed/done/60:.1f} min", flush=True)
    return embeddings


def nearest(query, bank, leave_one_out=False, chunk=128):
    """Euclidean 1-NN, exactly the prior detector's distance."""
    bank = np.ascontiguousarray(bank, dtype=np.float32)
    bank_sq = np.einsum("ij,ij->i", bank, bank)
    out = np.empty(len(query), dtype=np.float32)
    for start in range(0, len(query), chunk):
        x = np.ascontiguousarray(query[start:start + chunk], dtype=np.float32)
        sq = np.einsum("ij,ij->i", x, x)[:, None] + bank_sq[None, :] - 2 * (x @ bank.T)
        if leave_one_out:
            sq[np.arange(len(x)), start + np.arange(len(x))] = np.inf
        out[start:start + len(x)] = np.sqrt(np.maximum(sq.min(axis=1), 0))
    return out


def evaluate_fold(df, features, fold):
    holdout = df.fold.eq(fold).to_numpy()
    healthy = df.fault_mode.eq("none").to_numpy()
    train = ~holdout & healthy
    if not train.any() or not (holdout & healthy).any() or not (holdout & ~healthy).any():
        raise ValueError(f"Invalid fold {fold}")
    if set(df.loc[train, SID]) & set(df.loc[holdout, SID]):
        raise ValueError("Session leakage")

    rear, front = features[:, 0], features[:, 1]
    result = df.loc[holdout].copy()
    thresholds = {}
    for name, view in [("rear", rear), ("residual", rear - .5 * front)]:
        bank = view[train]
        loo = nearest(bank, bank, leave_one_out=True)
        threshold = float(np.quantile(loo, .95))
        if not np.isfinite(threshold) or threshold <= 0:
            raise ValueError(f"Invalid healthy threshold for {name}")
        result[name + "_distance"] = nearest(view[holdout], bank)
        thresholds[name] = threshold

    median_events = float(df.loc[train, "events"].median())
    if not np.isfinite(median_events) or median_events <= 0:
        raise ValueError("Expected positive healthy median event count")
    result["telemetry_fallback"] = result.events.isna()
    a = np.sqrt((result.events.fillna(median_events) / median_events).clip(0, 4))
    weight = .25 / (1 + (a - 1).abs())
    result["context_score"] = ((1 - weight) * result.residual_distance / thresholds["residual"]
                               + weight * result.rear_distance / thresholds["rear"]) / (1 + .05 * a)
    # Same causal 15-clip median and severe-fault rule as BeltWatch Temporal.
    # Process in time order; history is local to each session.
    result["temporal_score"] = np.nan
    for _, group in result.groupby(SID, sort=False):
        monitor = PrintMonitor()
        ordered = group.sort_values("clip_start_seconds")
        result.loc[ordered.index, "temporal_score"] = [
            monitor.update(ordinal, score)
            for ordinal, score in enumerate(ordered.context_score, start=1)
        ]
    result["alarm"] = result.temporal_score.gt(1)
    result["is_fault"] = result.fault_mode.ne("none")
    result["correct"] = result.alarm.eq(result.is_fault)
    if not np.isfinite(result.temporal_score).all():
        raise ValueError("Incomplete temporal scores")
    info = dict(fold=fold, train_clips=int(train.sum()), test_clips=int(holdout.sum()),
                train_sessions=int(df.loc[train, SID].nunique()),
                test_sessions=int(result[SID].nunique()), median_events=median_events,
                rear_threshold=thresholds["rear"], residual_threshold=thresholds["residual"])
    return result, info


def metrics(df):
    truth = df.is_fault
    alarm = df.alarm
    tp = int((truth & alarm).sum())
    tn = int((~truth & ~alarm).sum())
    fp = int((~truth & alarm).sum())
    fn = int((truth & ~alarm).sum())
    return dict(n=len(df), normal=int((~truth).sum()), faulty=int(truth.sum()),
                tp=tp, tn=tn, fp=fp, fn=fn, accuracy=(tp + tn)/len(df),
                auroc=roc_auc_score(truth, df.temporal_score),
                pauc=roc_auc_score(truth, df.temporal_score, max_fpr=.1),
                precision=precision_score(truth, alarm, zero_division=0),
                recall=recall_score(truth, alarm, zero_division=0),
                f1=f1_score(truth, alarm, zero_division=0), fpr=fp/(fp+tn),
                telemetry_fallback=int(df.telemetry_fallback.sum()))


def report(results, fold_infos, output):
    result = pd.concat(results).sort_values([SID, "clip_start_seconds"])
    if len(result) != 9067 or not result.index.is_unique:
        raise ValueError("Full-dataset report requires 9067 unique predictions")
    rows = [dict(scope="overall", **metrics(result))]
    for fault in FAULTS[1:]:
        rows.append(dict(scope=fault, **metrics(result[result.fault_mode.isin(["none", fault])])))
    table = pd.DataFrame(rows)
    table.to_csv(output / "metrics.csv", index=False)
    by_fold = pd.DataFrame([info | metrics(part) for info, part in zip(fold_infos, results)])
    by_fold.to_csv(output / "by_fold.csv", index=False)
    result.to_csv(output / "predictions.csv")
    sessions = result.reset_index().groupby([SID, "fold", "fault_mode"]).agg(
        n=("clip_uid", "size"), alarms=("alarm", "sum"), correct=("correct", "sum"),
        telemetry_fallback=("telemetry_fallback", "sum"),
        median_score=("temporal_score", "median")).reset_index()
    sessions["alarm_rate"] = sessions.alarms / sessions.n
    sessions.to_csv(output / "by_session.csv", index=False)
    with (output / "run_info.json").open("w", encoding="utf-8") as file:
        json.dump({"model": "temporal_sslam_telemetry", "protocol": "four session-disjoint folds",
                   "audio_channels": ["ch1", "ch2"], "history": 15, "current_weight": 0.5,
                   "severe_threshold": 1.35, "reference_quantile": 0.95,
                   "folds": fold_infos, "complete": True}, file, indent=2)
    print(table.round(5).to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--work", type=Path, default=HERE / "work")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--batch", type=int, default=1, help="Paired audio clips per SSLAM batch")
    parser.add_argument("--checkpoint", type=Path, help="Existing verified SSLAM model.safetensors")
    parser.add_argument("--check", action="store_true", help="Check clip counts, pairing and telemetry")
    args = parser.parse_args()
    if args.batch < 1:
        parser.error("--batch must be positive")
    if args.checkpoint is not None and not args.checkpoint.is_file():
        parser.error("--checkpoint file does not exist")
    root, work = args.root.resolve(), args.work.resolve()
    cache = work / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    df = read_manifest(root)
    print(pd.crosstab(df.fold, df.fault_mode).to_string(), flush=True)
    df["events"] = telemetry_counts(df, root)
    df.to_csv(work / "manifest.csv")
    names = set(df.front_file) | set(df.rear_file)
    if args.check:
        present = {p.name for p in (root / "data").rglob("*.wav") if p.name in names}
        print(f"Paired clip count: {len(df)} | WAVs present: {len(present)}/{len(names)}")
        print(f"Telemetry fallback clips: {df.events.isna().sum()}")
        print("Missing WAVs will be extracted automatically on the full run if archives are present.")
        return
    output = work / "results"
    output.mkdir(exist_ok=True)
    # A completion receipt is written only after every fold finishes.
    (output / "run_info.json").unlink(missing_ok=True)
    features = extract_features(df, root, cache, args.batch, args.device, args.checkpoint)
    results, fold_infos = [], []
    for fold in range(len(GROUPS)):
        print(f"Scoring fold {fold+1}/{len(GROUPS)}", flush=True)
        part, info = evaluate_fold(df, features, fold)
        results.append(part)
        fold_infos.append(info)
        print(pd.Series(metrics(part)).round(5).to_string(), flush=True)
    report(results, fold_infos, output)
    print("Complete results:", output, flush=True)


if __name__ == "__main__":
    main()
