"""Run next to beltwatch_residual.py using the original residual_results folder.
Reuses existing weights. Calibration parameters come only from the validation fold.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

import beltwatch_residual as bw


@torch.inference_mode()
def outputs(net, audio, context, ids, batch):
    values = []
    for part in ids.split(batch):
        binary, types = net(audio[part].to(bw.DEVICE), context[part].to(bw.DEVICE))
        # Log odds of any fault vs normal according to the auxiliary classifier.
        auxiliary = torch.logsumexp(types[:, 1:], dim=1) - types[:, 0]
        values.append(torch.stack([binary, auxiliary], 1).cpu())
    scores = torch.cat(values).numpy()
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite model scores")
    return scores


def combine(values, weight):
    return (1 - weight) * values[:, 0] + weight * values[:, 1]


def select(values, fault, cap):
    """Maximize validation recall under the FPR cap. Prefer pAUC to break ties."""
    y = fault != 0
    best = None
    for weight in [0., .5, 1.]:
        score = combine(values, weight)
        normal = np.sort(score[~y])[::-1]
        allowed = int(np.floor(cap * len(normal)))
        # Strictly exceed the first disallowed negative, including tied values.
        threshold = float(np.nextafter(normal[allowed], np.float32(np.inf)))
        detected = score >= threshold
        fpr = detected[~y].mean()
        recall = detected[y].mean()
        key = (recall, roc_auc_score(y, score, max_fpr=.1), -fpr, -weight)
        if best is None or key > best:
            best = key
            params = dict(aux_weight=weight, threshold=threshold, val_recall=recall, val_fpr=fpr)
    return params


def run(args):
    torch.set_num_threads(min(4, torch.get_num_threads()))
    if args.out.resolve() == args.saved.resolve():
        raise ValueError("Choose a separate output directory for calibration.")
    args.out.mkdir(exist_ok=True, parents=True)
    records, settings = [], []
    df, audio, context = bw.load(args.root, args.out)
    history = pd.read_csv(args.saved / 'predictions.csv')
    if set(history.model) != {'residual_cnn'} or history.duplicated(['seed','clip_uid']).any():
        raise ValueError("Expected the original residual CNN predictions.csv with one row per seed and clip.")
    if set(history.fold) != set(range(4)) or len(history) != len(df) * history.seed.nunique():
        raise ValueError("Incomplete original run. Expected four folds per seed.")
    for seed in sorted(history.seed.unique()):
        original = history[history.seed == seed].set_index("clip_uid").loc[df.clip_uid].reset_index()
        for col in ['fold', bw.SID, 'fault']:
            if not np.array_equal(original[col], df[col]):
                raise ValueError(f"Original cache mismatch in {col}")
        for fold in range(4):
            path = args.saved / f"seed{seed}_fold{fold}.pt"
            net, old_threshold = bw.restore(path)
            val_fold = (fold + 1) % 4
            val = torch.from_numpy(np.flatnonzero(df.fold == val_fold))
            test = torch.from_numpy(np.flatnonzero(df.fold == fold))
            validation = outputs(net, audio, context, val, args.batch)
            params = select(validation, df.fault.to_numpy()[val.numpy()], args.cap)
            # All score and threshold choices are frozen before processing test clips.
            values = outputs(net, audio, context, test, args.batch)
            prior = original.iloc[test.numpy()]
            if (not np.allclose(prior.threshold, old_threshold)
                    or not np.allclose(prior.score, values[:, 0], atol=.002, rtol=.0005)):
                raise ValueError(f"Checkpoint {path} does not reproduce the saved scores. Check cache and weights.")
            settings.append(dict(seed=seed, fold=fold, validation_fold=val_fold,
                                 cap=args.cap, original_threshold=old_threshold, **params))
            score = combine(values, params['aux_weight'])
            rows = df.iloc[test.numpy()].assign(
                seed=seed, threshold=params['threshold'], aux_weight=params['aux_weight'],
                binary=values[:, 0], auxiliary=values[:, 1], score=score,
                alarm=score >= params['threshold'], original_alarm=prior.alarm.to_numpy(),
                original_score=prior.score.to_numpy())
            records.append(rows)
            print(f"Seed {seed} fold {fold}  auxiliary weight {params['aux_weight']:.1f}  "
                  f"validation FPR {params['val_fpr']:.2%}  validation recall {params['val_recall']:.2%}",
                  flush=True)
    pred = pd.concat(records, ignore_index=True)
    pred.to_csv(args.out / "predictions.csv", index=False)
    pd.DataFrame(settings).to_csv(args.out / "calibration.csv", index=False)
    metrics, faults = [], []
    for name in ['original', 'calibrated']:
        rows = pred if name == 'calibrated' else pred.assign(alarm=pred.original_alarm, score=pred.original_score)
        for (seed, fold), group in rows.groupby(['seed','fold']):
            metrics.append(dict(model=name, seed=seed, fold=fold, **bw.evaluate(group)))
        for kind, group in rows[rows.fault > 0].groupby('fault'):
            faults.append(dict(model=name, fault=bw.NAMES[kind], detected=group.alarm.sum(),
                               evaluations=len(group), recall=group.alarm.mean()))
    table = pd.DataFrame(metrics)
    table.to_csv(args.out / "by_fold.csv", index=False)
    comparison = table.groupby('model', sort=False)[bw.METRICS].mean()
    comparison.to_csv(args.out / "comparison.csv")
    pd.DataFrame(faults).to_csv(args.out / "fault_recall.csv", index=False)
    pred.groupby(['seed','fold',bw.SID,'fault']).agg(
        clips=('alarm','size'), before=('original_alarm','mean'), after=('alarm','mean')
    ).to_csv(args.out / "session_alarm_rates.csv")
    print("Held-out means in percent. The FPR cap applies to validation only.")
    print((100 * comparison).round(3).to_string())
    print(pd.DataFrame(faults).to_string(index=False))
    print("Saved to", args.out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--saved", type=Path, default=Path("residual_results"))
    parser.add_argument("--out", type=Path, default=Path("calibrated_results"))
    parser.add_argument("--cap", type=float, default=.015, help="Validation false positive rate limit")
    parser.add_argument("--batch", type=int, default=48)
    args = parser.parse_args()
    if not 0 <= args.cap < 1 or args.batch < 1:
        parser.error("Use a cap in [0,1) and a positive batch size.")
    run(args)
