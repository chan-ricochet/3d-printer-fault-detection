"""Score untouched sessions, compare paired folds and draw figures."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve, f1_score

from train import MODES, load_data, restore, score, split, transform


def metrics(y, logits, threshold):
    pred = (logits >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    fpr, recall, _ = roc_curve(y, logits, drop_intermediate=False)
    return dict(auroc=roc_auc_score(y, logits), fpr90=fpr[recall >= .90].min(),
                recall=tp / (tp + fn), fpr=fp / (tn + fp), f1=f1_score(y, pred),
                tn=tn, fp=fp, fn=fn, tp=tp)


def misalign(motion, sessions, seed):
    # A nonzero circular shift preserves every session's motion distribution.
    rng = np.random.default_rng(seed)
    shifted = motion.clone()
    for sid in np.unique(sessions):
        ix = np.flatnonzero(sessions == sid)
        shifted[ix] = motion[np.roll(ix, rng.integers(1, len(ix)))]
    return shifted


def plot_results(table, out):
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
    for mode, color in zip([*MODES, "shifted"], ["#315fa4", "#95733c", "#007667", "#bd4867"]):
        rows = table[table.model == mode]
        for ax, metric in zip(axes, ["fpr90", "fpr", "recall"]):
            ax.plot(rows.fold, 100 * rows[metric], "o-", color=color, label=mode)
    for ax, name in zip(axes, ["FPR at ≥90% recall (ROC)", "FPR at validation threshold", "Recall at validation threshold"]):
        ax.set_title(name, fontsize=11)
        ax.set_xticks(range(4), ["Slow", "Fast 1", "Fast 2", "Fast 3"])
        ax.set_ylim(-3, 103)
        ax.set_ylabel("Percent")
        ax.grid(axis="y", alpha=.2)
    axes[0].legend(fontsize=8)
    fig.savefig(out / "comparison.png", dpi=170)
    plt.close(fig)


def evaluate(d, digest, models, out):
    rows, predictions, histories = [], [], []
    seeds = set()
    for fold in range(4):
        train, val, test = split(d, fold)
        y = d["y"][test]
        sessions = d["session"][test]
        for mode in MODES:
            name = f"fold{fold}_{mode}"
            model, ck, stats = restore(models / f"{name}.pt", digest)
            if ck["mode"] != mode or ck["fold"] != fold:
                raise ValueError(f"Incorrect checkpoint in {name}")
            seeds.add(ck["seed"])
            histories.append(pd.read_csv(models / f"{name}.csv").assign(fold=fold, model=mode))
            a, m = transform(d["audio"][test], d["context"][test], stats)
            cases = {mode: m}
            if mode == "fusion":
                cases["shifted"] = misalign(m, sessions, 700 + fold)
            for tag, motion in cases.items():
                logits = score(model, a, motion)
                threshold = ck["threshold"]
                rows.append(dict(fold=fold, model=tag, epoch=ck["epoch"], threshold=threshold,
                                 val_auc=ck["val_auc"], **metrics(y, logits, threshold)))
                predictions.append(pd.DataFrame(dict(clip_uid=d["uid"][test], session=sessions,
                    fold=fold, model=tag, label=y, logit=logits, threshold=threshold,
                    alarm=(logits >= threshold).astype(int))))
    if len(seeds) != 1:
        raise ValueError("Mixed training seeds. Use one output folder per seed.")
    out.mkdir(exist_ok=True, parents=True)
    table = pd.DataFrame(rows)
    pred = pd.concat(predictions, ignore_index=True)
    if pred.duplicated(["clip_uid", "model"]).any() or len(pred) != 4 * len(d["y"]):
        raise ValueError("Each clip needs exactly one out-of-fold prediction per condition.")
    pred.to_csv(out / "predictions.csv", index=False)
    table.to_csv(out / "by_fold.csv", index=False)
    summary = table.groupby("model")[["fpr90", "auroc", "fpr", "recall", "f1"]].mean()
    summary.to_csv(out / "means.csv")
    fpr = table.pivot(index="fold", columns="model", values="fpr90")
    fpr["audio_minus_fusion_pp"] = 100 * (fpr.audio - fpr.fusion)
    fpr["shifted_minus_fusion_pp"] = 100 * (fpr.shifted - fpr.fusion)
    fpr.to_csv(out / "paired.csv")
    pd.concat(histories).to_csv(out / "learning_curves.csv", index=False)
    counts = pred.assign(false_alarm=(pred.alarm == 1) & (pred.label == 0),
                         missed=(pred.alarm == 0) & (pred.label == 1))
    counts.groupby(["model", "fold", "session", "label"]).agg(
        clips=("alarm","size"), alarms=("alarm","sum"), false_alarms=("false_alarm","sum"),
        missed=("missed","sum")).to_csv(out / "sessions.csv")
    plot_results(table, out)
    print(summary.round(4).to_string())
    print("\nAudio minus fusion FPR at >=90% recall (positive favours fusion):")
    print(fpr.audio_minus_fusion_pp.round(2).to_string())
    print(f"Mean change: {fpr.audio_minus_fusion_pp.mean():.2f} percentage points")
    print("Inspect both false alarms and achieved recall at validation thresholds in by_fold.csv.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    evaluate(*load_data(), args.models, args.out)
