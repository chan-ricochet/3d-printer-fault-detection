"""BeltWatch extension. Put beside train.py, download.py and the updated prepare.py.
From that folder run python multifault.py prepare, then python multifault.py train.
Outputs go under multifault/. Requires the five clipped volumes if WAVs are missing.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

import download
import prepare
from train import Detector, DEVICE, fit_stats, transform, seed_all, score, load_data

OUT = Path("multifault")
NAMES = ["normal", "belt", "extrusion", "collision"]
FAULTS = ["none", "belt_tension_abnormal", "extruder_cogging_or_no_extrusion", "toolhead_collision"]
SID = "release_session_id"
# Each block includes 3 slow loaded runs, one healthy motion run, 3 belt
# runs, one collision run and at least one extruder run. Retain the original belt folds.
GROUPS = [
    [1, 5, 9, 16, 29, 30, 31, 32, 34],
    [2, 6, 10, 13, 17, 20, 21, 22, 33, 35, 38],
    [3, 7, 11, 14, 18, 23, 24, 25, 36, 39, 40],
    [4, 8, 12, 15, 19, 26, 27, 28, 37, 41],
]
GROUP = {f"asd3dp_s{n:04d}": i for i, ids in enumerate(GROUPS) for n in ids}


def read_manifest():
    path = prepare.one_file(Path("data").rglob("event_clean_manifest.csv"), "clip manifest")
    df = pd.read_csv(path, keep_default_na=False)
    df = df[df.channel.eq("ch2")].copy()
    df["block"] = df[SID].map(GROUP)
    df["label"] = df.fault_mode.map(dict(zip(FAULTS, range(4))))
    if (set(df[SID]) != set(GROUP) or df.clip_uid.duplicated().any()
            or df.label.isna().any() or df.groupby(SID).label.nunique().max() != 1
            or df.label.value_counts().sort_index().tolist() != [4766, 2352, 1052, 897]):
        raise ValueError("Check ASD3DP v0.4.3 labels and ch2 session counts.")
    df["condition_group"] = df.label.map(dict(enumerate(NAMES)))
    normal = df.label.eq(0)
    df.loc[normal & df.protocol_axis.str.startswith("print_"), "condition_group"] = "normal_loaded"
    df.loc[normal & df.protocol_axis.str.startswith("motion_"), "condition_group"] = "normal_motion"
    if df.condition_group.value_counts().to_dict() != dict(
            normal_loaded=4079, normal_motion=687, belt=2352, extrusion=1052, collision=897):
        raise ValueError("Unexpected protocol groups. Check the manifest.")
    return df.sort_values([SID, "clip_start_seconds"]).reset_index(drop=True)


def wav_paths(wanted):
    paths = {}
    for path in Path("data").rglob("*.wav"):
        if path.name in wanted:
            if path.name in paths:
                raise ValueError(f"Duplicate file: {path.name}")
            paths[path.name] = path
    return paths


def build():
    df = read_manifest()
    print(pd.crosstab(df.block, df.condition_group))
    folder = prepare.one_file(Path("data").rglob("telemetry_sync/by_session"), "telemetry folder")
    df = prepare.attach_motion(df, folder, allow_partial=True)
    df.to_csv(OUT / "audit.csv", index=False)
    names = [Path(name).name for name in df.clip_audio_file]
    wanted = set(names)
    if len(wanted) != len(df):
        raise ValueError("Duplicate clip filenames.")
    paths = wav_paths(wanted)
    missing = wanted.difference(paths)
    if missing:
        for name in download.AUDIO:
            if not (download.ARCHIVES / name).is_file():
                raise FileNotFoundError(f"Missing archives/{name}. Restore the clipped volumes.")
        print(f"Extracting {len(missing)} additional front microphone WAVs from local archives.")
        # Select missing files by basename, preserving files already extracted.
        listing = OUT / "missing.txt"
        listing.write_text("\n".join(sorted(missing)) + "\n", encoding="utf-8")
        import shutil
        import subprocess
        binary = shutil.which("7z") or shutil.which("7zz") or r"C:\Program Files\7-Zip\7z.exe"
        subprocess.run([binary, "x", str(download.ARCHIVES / download.AUDIO[0]),
                        "-aos", "-odata", "-ir@" + str(listing)], check=True)
        paths = wav_paths(wanted)
        if wanted.difference(paths):
            raise FileNotFoundError(f"Missing WAV after extraction: {min(wanted.difference(paths))}")
    audio = np.empty((len(df), 64, 250), dtype=np.float32)
    for i, name in enumerate(names):
        audio[i] = prepare.spectrogram(paths[name])
        if (i + 1) % 500 == 0:
            print(f"{i+1}/{len(df)}", flush=True)
    tmp = OUT / "data.tmp.npz"
    np.savez(tmp, audio=audio, context=df[prepare.FEATURES].to_numpy(dtype=np.float32),
             y=df.label.to_numpy(dtype=np.int64), block=df.block.to_numpy(dtype=int),
             uid=df.clip_uid.to_numpy(dtype=str), session=df[SID].to_numpy(dtype=str),
             group=df.condition_group.to_numpy(dtype=str))
    tmp.replace(OUT / "data.npz")
    print("Saved multifault/data.npz. Next run python multifault.py train")


def completed_weights(stem, metadata, stats):
    """Only reuse finished runs from the same experiment."""
    path = stem.with_suffix(".pt")
    if not path.exists():
        return None
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if "fingerprint" in saved:
        matches = all(saved.get(key) == value for key, value in metadata.items())
    else:
        # Older checkpoints predate cache hashes. Check the original defaults,
        # normalization statistics and completed training history.
        matches = (metadata["batch"] == 32 and metadata["epochs"] == 15
                   and all(saved.get(k) == metadata[k] for k in ("seed", "mode", "fold", "classes"))
                   and all(torch.equal(saved["stats"][k], torch.as_tensor(v)) for k, v in stats.items()))
        if matches:
            history = pd.read_csv(stem.with_suffix(".csv"))
            matches = len(history) == min(metadata["epochs"], saved["epoch"] + 4)
    if not matches:
        raise ValueError(f"{path} does not match this run. Check the cache and settings or use a new seed.")
    print(f"Reusing {path.name} (best epoch {saved['epoch']})", flush=True)
    return saved["state"]


def train_fold(d, fold, mode, args, folder, digest):
    seed_all(args.seed + fold)
    test = d["block"] == fold
    val = d["block"] == (fold + 1) % 4
    train = ~(test | val)
    for mask in (train, val, test):
        if set(d["y"][mask]) != set(range(4)):
            raise ValueError("Every partition must contain all four classes.")
    if any(len(set(d["block"][d["session"] == s])) != 1 for s in np.unique(d["session"])):
        raise ValueError("Session leakage.")
    stats = fit_stats(d["audio"][train], d["context"][train])
    stem = folder / f"{mode}_fold{fold}"
    metadata = dict(mode=mode, classes=NAMES, fold=fold, seed=args.seed, batch=args.batch,
                    epochs=args.epochs, fingerprint=digest)
    net = Detector(mode)
    net.head[-1] = nn.Linear(32, 4)
    net.to(DEVICE)
    weights = completed_weights(stem, metadata, stats) if args.resume else None
    if weights is None:
        weights = fit_model(net, d, train, val, stats, stem, metadata)
    net.load_state_dict(weights)
    return test_predictions(net, d, test, stats, fold, mode)


def fit_model(net, d, train, val, stats, stem, metadata):
    fold, mode = metadata["fold"], metadata["mode"]
    y = torch.from_numpy(d["y"][train])
    inputs = transform(d["audio"][train], d["context"][train], stats)
    loader = DataLoader(TensorDataset(*inputs, y), batch_size=metadata["batch"], shuffle=True,
                        generator=torch.Generator().manual_seed(metadata["seed"] + fold))
    valid_inputs = transform(d["audio"][val], d["context"][val], stats)
    criterion = nn.CrossEntropyLoss(weight=(1 / torch.bincount(y).float()).to(DEVICE))
    opt = torch.optim.AdamW(net.parameters(), lr=.001, weight_decay=.0001)
    best = -1
    best_epoch = 0
    history = []
    for epoch in range(1, metadata["epochs"] + 1):
        net.train()
        losses = []
        for a, m, target in loader:
            opt.zero_grad(set_to_none=True)
            loss = criterion(net(a.to(DEVICE), m.to(DEVICE)), target.to(DEVICE))
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite loss. Inspect multifault/audit.csv.")
            loss.backward()
            opt.step()
            losses.append(loss.item())
        pred = score(net, *valid_inputs).argmax(1)
        f1 = f1_score(d["y"][val], pred, average="macro", zero_division=0)
        history.append(dict(epoch=epoch, train_loss=np.mean(losses), val_macro_f1=f1))
        print(f"Fold {fold} {mode} epoch {epoch}: validation macro F1 {f1:.4f}", flush=True)
        if f1 > best:
            best, best_epoch = f1, epoch
            weights = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        elif epoch - best_epoch >= 4:
            break
    tmp = stem.with_suffix(".tmp.pt")
    torch.save(dict(**metadata, state=weights, epoch=best_epoch,
                    stats={k: torch.as_tensor(v) for k, v in stats.items()}), tmp)
    pd.DataFrame(history).to_csv(stem.with_suffix(".csv"), index=False)
    tmp.replace(stem.with_suffix(".pt"))
    return weights


def test_predictions(net, d, test, stats, fold, mode):
    a, m = transform(d["audio"][test], d["context"][test], stats)
    sessions = d["session"][test]
    cases = {mode: m}
    if mode == "fusion":
        from evaluate import misalign
        # A one-clip session has no alternative motion vector within that session.
        eligible = pd.Series(sessions).duplicated(keep=False).to_numpy(dtype=bool, copy=True)
        shifted = m.clone()
        shifted[eligible] = misalign(m[eligible], sessions[eligible], 700 + fold)
        if not eligible.all():
            print("Kept original motion for single-clip sessions:", sessions[~eligible].tolist())
        cases["shifted"] = shifted
    outputs = []
    for tag, motion in cases.items():
        labels = score(net, a, motion).argmax(1)
        outputs.append(pd.DataFrame(dict(model=tag, fold=fold, session=sessions,
            clip_uid=d["uid"][test], group=d["group"][test],
            actual=np.array(NAMES)[d["y"][test]], predicted=np.array(NAMES)[labels])))
    return pd.concat(outputs, ignore_index=True)


def summarize(pred, folder):
    if pred.duplicated(["clip_uid", "model"]).any():
        raise ValueError("Duplicate test predictions.")
    pred.to_csv(folder / "predictions.csv", index=False)
    rows = []
    for mode, group in pred.groupby("model"):
        report = classification_report(group.actual, group.predicted, labels=NAMES,
                                       output_dict=True, zero_division=0)
        pd.DataFrame(report).T.to_csv(folder / f"{mode}_class_metrics.csv")
        cm = confusion_matrix(group.actual, group.predicted, labels=NAMES)
        pd.DataFrame(cm, index=NAMES, columns=NAMES).to_csv(folder / f"{mode}_confusion.csv")
        for fold, part in [*group.groupby("fold"), ("pooled", group)]:
            row = dict(model=mode, fold=fold, macro_f1=f1_score(
                part.actual, part.predicted, labels=NAMES, average="macro", zero_division=0))
            for condition, samples in part.groupby("group"):
                if condition.startswith("normal"):
                    row[condition+"_fpr"] = samples.predicted.ne("normal").mean()
                else:
                    row[condition+"_recall"] = samples.predicted.eq(condition).mean()
            rows.append(row)
    summary = pd.DataFrame(rows)
    summary.to_csv(folder / "summary.csv", index=False)
    print(summary[summary.fold == "pooled"].round(4).to_string(index=False))
    print("Results:", folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["prepare", "train"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--resume", action="store_true", help="Reuse completed models and rebuild test predictions")
    args = parser.parse_args()
    if args.batch < 1 or args.epochs < 1:
        parser.error("Use positive batch and epoch counts.")
    OUT.mkdir(exist_ok=True)
    if args.step == "prepare":
        build()
    else:
        folder = OUT / f"seed{args.seed}"
        folder.mkdir(exist_ok=True)
        print("Device:", DEVICE)
        data, digest = load_data(OUT / "data.npz")
        frames = [train_fold(data, fold, mode, args, folder, digest)
                  for fold in range(4) for mode in ("audio", "motion", "fusion")]
        summarize(pd.concat(frames, ignore_index=True), folder)
