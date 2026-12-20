"""One supervised detector for the BeltWatch multifault cache. Python 3.10+.
Run from BeltWatch: python beltwatch_residual.py
Requires numpy, pandas, scikit-learn and PyTorch. No pretrained downloads.
Each saved checkpoint contains the training normalization, healthy reference,
network weights, and validation threshold for one fold and seed.
"""
import argparse
import copy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score, roc_auc_score, roc_curve
from torch import nn
from torch.nn import functional as F

SID = "release_session_id"
TIME = "release_time_seconds"
FIELDS = ["gcode_move_speed", "toolhead_x", "toolhead_y", "extruder_velocity"]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
NAMES = ["normal", "belt", "extrusion", "collision"]
METRICS = ["auroc", "pauc", "fpr90", "fpr", "recall", "accuracy", "f1"]


def telemetry(path, starts):
    """Last known state at 20 Hz. Aggregate four samples per 200 ms bin."""
    shape = (len(starts), 50, 9)
    try:
        raw = pd.read_csv(path, low_memory=False)
    except (FileNotFoundError, pd.errors.EmptyDataError):
        return np.full(shape, np.nan, np.float32)
    raw.columns = raw.columns.str.strip().str.lower().str.lstrip("\ufeff")
    table = raw.reindex(columns=[TIME] + FIELDS).apply(pd.to_numeric, errors="coerce")
    table = table.replace([np.inf, -np.inf], np.nan).dropna(subset=[TIME])
    table = table.sort_values(TIME, kind="stable")
    if table.empty:
        return np.full(shape, np.nan, np.float32)
    stamps = table[TIME].to_numpy(float)
    times = starts[:, None] + np.arange(200) / 20
    idx = stamps.searchsorted(times, side="right") - 1
    state = table[FIELDS].ffill().to_numpy(float)[idx.clip(0)]
    state[(idx < 0) | (times > stamps[-1])] = np.nan
    speed, x, y, feed = state.transpose(2, 0, 1)
    dx = np.diff(x, prepend=x[:, :1]) * 20
    dy = np.diff(y, prepend=y[:, :1]) * 20
    change = np.abs(np.diff(speed, prepend=speed[:, :1]))
    feed_change = np.abs(np.diff(feed, prepend=feed[:, :1]))
    channels = [np.abs(speed), change, np.abs(dx), np.abs(dy), np.hypot(dx, dy),
                np.maximum(feed, 0), np.maximum(-feed, 0), feed_change,
                np.where(np.isfinite(feed), feed > .05, np.nan)]
    bins = np.stack(channels, axis=-1).reshape(len(starts), 50, 4, -1).mean(2)
    return np.log1p(bins).astype(np.float32)


def load(root, out):
    folder = root / "multifault"
    with np.load(folder / "data.npz", allow_pickle=False) as cache:
        audio = torch.from_numpy(cache["audio"]).float()
        df = pd.DataFrame({"clip_uid": cache["uid"], SID: cache["session"],
                           "fold": cache["block"], "fault": cache["y"]})
    audit = pd.read_csv(folder / "audit.csv", keep_default_na=False).set_index("clip_uid")
    if not audit.index.is_unique or df.clip_uid.duplicated().any():
        raise ValueError("Duplicate clip IDs in cache or manifest")
    audit = audit.loc[df.clip_uid].reset_index()
    if (audio.shape != (len(df), 64, 250) or not np.isfinite(audio.numpy()).all()
            or not np.array_equal(audit[SID], df[SID])
            or not np.array_equal(audit.label, df.fault)
            or not np.array_equal(audit.block, df.fold)
            or not audit.channel.eq("ch2").all()
            or not np.allclose(audit.clip_end_seconds - audit.clip_start_seconds, 10)
            or set(df.fold) != set(range(4)) or df.groupby(SID).fold.nunique().max() != 1
            or not df.fault.isin(range(4)).all()):
        raise ValueError("Check ch2 cache, manifest labels, ten-second windows and session folds")
    paths = list((root / "data").rglob("telemetry_sync/by_session"))
    if len(paths) != 1:
        raise ValueError(f"Expected one telemetry_sync/by_session folder, found {paths}")
    context = np.empty((len(df), 50, 9), np.float32)
    for session, group in df.groupby(SID):
        starts = audit.loc[group.index, "clip_start_seconds"].to_numpy(float)
        context[group.index] = telemetry(paths[0] / f"{session}.csv", starts)
    df["coverage"] = np.isfinite(context).mean(axis=(1, 2))
    df.groupby(SID).coverage.agg(["size", "mean", "min"]).to_csv(out / "coverage.csv")
    print(pd.crosstab(df.fold, df.fault))
    print(f"Telemetry coverage {df.coverage.mean():.2%}. Missing values use healthy means.")
    return df, audio, torch.from_numpy(context)


def design(context, mean, scale):
    # Missing measurements contribute zero deviation in both feature groups.
    z = ((context - mean) / scale).nan_to_num().clamp(-4, 4)
    return torch.cat([z, z.square(), torch.ones_like(z[..., :1])], dim=-1)


def healthy_reference(audio, context, healthy):
    """Regularized least squares for expected healthy log-mel power in each band."""
    c = context[healthy].reshape(-1, context.size(-1))
    if not torch.isfinite(c).any():
        raise ValueError("No healthy training telemetry. Inspect coverage.csv and CSV headers.")
    mean = c.nanmean(0).nan_to_num()
    scale = (c - mean).square().nanmean(0).sqrt().nan_to_num()
    scale[scale < .01] = 1
    features = design(c, mean, scale).double()
    sound = audio[healthy]
    sd, mu = torch.std_mean(sound, dim=(0, 2))
    sd = sd.clamp_min(.01)
    target = sound.reshape(len(healthy), 64, 50, 5).mean(-1).transpose(1, 2).reshape(-1, 64)
    target = ((target - mu) / sd).double()
    penalty = torch.eye(features.size(1), dtype=torch.double) * (.02 * len(features))
    penalty[-1, -1] = 0
    beta = torch.linalg.solve(features.T @ features + penalty, features.T @ target)
    return dict(mean=mean, scale=scale, mu=mu, sd=sd, beta=beta.float())


class Detector(nn.Module):
    def __init__(self, reference):
        super().__init__()
        for key, value in reference.items():
            self.register_buffer(key, value)
        layers = []
        for cin, cout, pool in [(2, 16, (2, 2)), (16, 32, (2, 2)), (32, 64, (2, 2))]:
            layers.extend([nn.Conv2d(cin, cout, 3, padding=1, bias=False),
                           nn.BatchNorm2d(cout), nn.SiLU(), nn.MaxPool2d(pool)])
        self.encoder = nn.Sequential(*layers)
        self.embedding = nn.Sequential(nn.Linear(64 * 4 * 3, 96), nn.LayerNorm(96),
                                       nn.SiLU(), nn.Dropout(.2))
        self.binary = nn.Linear(96, 1)
        self.auxiliary = nn.Linear(96, 4)

    def forward(self, audio, context):
        x = (audio - self.mu[:, None]) / self.sd[:, None]
        expected = design(context, self.mean, self.scale) @ self.beta
        expected = expected.transpose(1, 2).repeat_interleave(5, dim=2).clamp(-3, 3)
        if self.training:
            # Small gain changes in dB. Occasionally hide the reference for a whole clip.
            x = x + torch.randn_like(x[:, :1, :1]) * .7 / self.sd[:, None]
            expected = expected * (torch.rand_like(x[:, :1, :1]) > .15)
        pair = torch.stack([x, x - expected], dim=1).clamp(-8, 8)
        h = self.encoder(pair)
        # Keep four frequency regions. Short bursts can disappear under mean pooling.
        h = F.adaptive_avg_pool2d(h, (4, h.shape[-1])).flatten(1, 2)
        peaks = h.topk(3, dim=-1).values.mean(-1)
        emb = self.embedding(torch.cat([h.mean(-1), h.std(-1), peaks], dim=1))
        return self.binary(emb).squeeze(1), self.auxiliary(emb)


@torch.no_grad()
def predict(net, audio, context, ids, batch):
    net.eval()
    scores = []
    for index in ids.split(batch):
        logit, _ = net(audio[index].to(DEVICE), context[index].to(DEVICE))
        scores.append(logit.cpu())
    return torch.cat(scores).numpy()


def train_one(audio, context, labels, train, val, seed, args):
    torch.manual_seed(seed)
    healthy = train[labels[train] == 0]
    net = Detector(healthy_reference(audio, context, healthy)).to(DEVICE)
    optimizer = torch.optim.AdamW(net.parameters(), lr=.001, weight_decay=.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=.00008)
    counts = torch.bincount(labels[train], minlength=4).float()
    # Moderate rare-class emphasis, with equal total weight for healthy and faulty clips.
    weights = counts.clamp_min(1).rsqrt()
    weights[0] = (counts[1:] * weights[1:]).sum() / counts[0]
    weights = weights.to(DEVICE)
    truth = (labels[val].numpy() != 0).astype(int)
    best = -np.inf
    order = torch.Generator().manual_seed(seed)
    for epoch in range(1, args.epochs + 1):
        net.train()
        for ids in train[torch.randperm(len(train), generator=order)].split(args.batch):
            fault = labels[ids].to(DEVICE)
            optimizer.zero_grad(set_to_none=True)
            logits, types = net(audio[ids].to(DEVICE), context[ids].to(DEVICE))
            loss = F.binary_cross_entropy_with_logits(logits, (fault != 0).float(), reduction="none")
            loss = loss + .4 * F.cross_entropy(types, fault, reduction="none")
            loss = (loss * weights[fault]).sum() / weights[fault].sum()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 5., error_if_nonfinite=True)
            optimizer.step()
        schedule.step()
        scores = predict(net, audio, context, val, args.batch)
        quality = roc_auc_score(truth, scores, max_fpr=.1)
        print(f"Epoch {epoch:2d}  validation pAUC {quality:.5f}", flush=True)
        if quality > best:
            best = quality
            state = copy.deepcopy(net.state_dict())
            chosen = epoch
            positives = np.sort(scores[truth == 1])
            threshold = float(positives[len(positives) - int(np.ceil(.9 * len(positives)))])
    net.load_state_dict(state)
    return net, chosen, threshold


def evaluate(rows):
    y = rows.fault.to_numpy() != 0
    alarm = rows.alarm.to_numpy()
    scores = rows.score.to_numpy()
    fpr, recall, _ = roc_curve(y, scores, drop_intermediate=False)
    return dict(auroc=roc_auc_score(y, scores), pauc=roc_auc_score(y, scores, max_fpr=.1),
                fpr90=fpr[recall >= .90].min(), fpr=alarm[~y].mean(), recall=alarm[y].mean(),
                accuracy=(alarm == y).mean(), f1=f1_score(y, alarm),
                fp=int(alarm[~y].sum()), missed=int((~alarm[y]).sum()))


def report(rows, out):
    rows.to_csv(out / "predictions.csv", index=False)
    results = [dict(seed=seed, fold=fold, **evaluate(group))
               for (seed, fold), group in rows.groupby(["seed", "fold"])]
    table = pd.DataFrame(results)
    table.to_csv(out / "by_fold.csv", index=False)
    summary = table[METRICS].mean().to_frame().T
    summary.insert(0, "model", "residual_cnn")
    summary.to_csv(out / "comparison.csv", index=False)
    rows.groupby(["seed", "fold", SID, "fault"]).alarm.agg(["size", "sum", "mean"]).to_csv(
        out / "session_alarm_rates.csv")
    faults = rows[rows.fault != 0].groupby("fault").alarm.agg(["size", "sum", "mean"])
    faults.index = [NAMES[i] for i in faults.index]
    faults.columns = ["evaluations", "detected", "recall"]
    faults.to_csv(out / "fault_recall.csv")
    print("Mean across seed/fold pairs (percent)")
    print((100 * summary[METRICS]).round(3).to_string(index=False))
    print(faults)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--out", type=Path, default=Path("residual_results"))
    parser.add_argument("--batch", type=int, default=48)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if min(args.epochs, args.batch) < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Use positive epochs and batch size, and distinct seeds.")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    print("Device", DEVICE)
    args.out.mkdir(exist_ok=True, parents=True)
    df, audio, context = load(args.root, args.out)
    labels = torch.tensor(df.fault.to_numpy(), dtype=torch.long)
    predictions = []
    for seed in args.seeds:
        for fold in range(4):
            validation = (fold + 1) % 4
            masks = [~df.fold.isin([fold, validation]), df.fold == validation, df.fold == fold]
            train, val, test = [torch.from_numpy(np.flatnonzero(mask)) for mask in masks]
            for ids in (train, val, test):
                if (labels[ids] != 0).unique().numel() != 2:
                    raise ValueError("Every partition needs normal and faulty clips")
            if args.check:
                net = Detector(healthy_reference(audio, context, train[labels[train] == 0])).to(DEVICE)
                scores = predict(net, audio, context, val[:4], args.batch)
                if not np.isfinite(scores).all():
                    raise ValueError("Invalid forward pass")
                if fold == 3:
                    print("All folds passed. Run without --check to train.")
                    return
                continue
            print(f"Seed {seed}  test fold {fold}  validation fold {validation}", flush=True)
            net, epoch, threshold = train_one(audio, context, labels, train, val, seed, args)
            scores = predict(net, audio, context, test, args.batch)
            rows = df.iloc[test.numpy()].assign(model="residual_cnn", seed=seed, epoch=epoch,
                                               threshold=threshold, score=scores, alarm=scores >= threshold)
            predictions.append(rows)
            print(evaluate(rows), flush=True)
            checkpoint = args.out / f"seed{seed}_fold{fold}.pt"
            temp = checkpoint.with_suffix(".tmp")
            torch.save(dict(state=net.state_dict(), epoch=epoch, threshold=threshold,
                            seed=seed, fold=fold), temp)
            temp.replace(checkpoint)
    report(pd.concat(predictions, ignore_index=True), args.out)


def restore(path):
    """Return an eval-mode detector and logit threshold for [B,64,250] and [B,50,9]."""
    saved = torch.load(path, map_location="cpu", weights_only=True)
    state = saved["state"]
    net = Detector({k: state[k] for k in ("mean", "scale", "mu", "sd", "beta")})
    net.load_state_dict(state)
    return net.to(DEVICE).eval(), saved["threshold"]


if __name__ == "__main__":
    main()
