"""BeltWatch gated fusion and audio-to-fusion knowledge distillation.

Place beside train.py, evaluate.py and multifault.py. Run in BeltWatch:
    python distill.py
    python distill.py --folds 3

The four-fold run reads existing completed baselines in multifault/seed42.
The three-fold experiment trains its own baselines on its new session split.
Both commands automatically reuse compatible finished models in distillation/.
All scores are from held-out sessions. The binary scores collapse the four
predicted classes to normal vs any fault on these same sessions.
"""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

import multifault as mf
from train import Detector, DEVICE, fit_stats, load_data, score, seed_all, transform

# Each new block contains one of the three long collision sessions (34-36).
# Session 37 contains a single clip. Keep it alongside a long session.
THREE_GROUPS = [
    [1, 4, 7, 10, 13, 16, 17, 20, 23, 26, 29, 32, 38, 34],
    [2, 5, 8, 11, 14, 18, 21, 24, 27, 30, 33, 41, 35, 37],
    [3, 6, 9, 12, 15, 19, 22, 25, 28, 31, 39, 40, 36],
]
ALPHA = 0.30
TEMPERATURE = 3.0
BASELINES = ("audio", "motion", "fusion")


class GatedFusion(nn.Module):
    """Project the two encoders into a common space and gate each feature."""
    def __init__(self):
        super().__init__()
        base = Detector("fusion")
        self.audio = base.audio
        self.motion = base.motion
        self.audio_projection = nn.Sequential(nn.Linear(64, 32), nn.LayerNorm(32))
        self.motion_projection = nn.Sequential(nn.Linear(8, 32), nn.LayerNorm(32))
        self.gate = nn.Linear(64, 32)
        self.head = nn.Sequential(nn.Linear(32, 32), nn.ReLU(), nn.Dropout(.25),
                                  nn.Linear(32, len(mf.NAMES)))

    def forward(self, audio, motion):
        a = self.audio_projection(self.audio(audio))
        m = self.motion_projection(self.motion(motion))
        gate = torch.sigmoid(self.gate(torch.cat([a, m], dim=1)))
        return self.head(gate * a + (1 - gate) * m)


def student_loss(logits, labels, class_weights, teacher_logits=None):
    """Same weighted classification loss in both students. Only KD adds KL."""
    hard = F.cross_entropy(logits, labels, weight=class_weights)
    if teacher_logits is None:
        return hard
    log_student = F.log_softmax(logits / TEMPERATURE, dim=1)
    soft_teacher = F.softmax(teacher_logits / TEMPERATURE, dim=1)
    soft = F.kl_div(log_student, soft_teacher, reduction="batchmean")
    return (1 - ALPHA) * hard + ALPHA * TEMPERATURE ** 2 * soft


def session_blocks(data, folds):
    groups = mf.GROUPS if folds == 4 else THREE_GROUPS
    mapping = {f"asd3dp_s{sid:04d}": i for i, ids in enumerate(groups) for sid in ids}
    if set(data["session"]) != set(mapping) or sum(map(len, groups)) != len(mapping):
        raise ValueError("Check that all 41 ASD3DP sessions occur in exactly one block.")
    if len(np.unique(data["uid"])) != len(data["y"]):
        raise ValueError("Duplicate clip IDs in the cache.")
    blocks = np.array([mapping[s] for s in data["session"]])
    if folds == 4 and not np.array_equal(blocks, data["block"]):
        raise ValueError("The four-fold cache differs from the original split.")
    for i in range(folds):
        if set(data["y"][blocks == i]) != set(range(4)):
            raise ValueError(f"Block {i} is missing one or more classes.")
    return blocks


def train_student(net, teacher, data, train, val, stats, stem, meta):
    audio, motion = transform(data["audio"][train], data["context"][train], stats)
    labels = torch.from_numpy(data["y"][train])
    tensors = [audio, motion, labels]
    if teacher is not None:
        # Precompute once on the training partition only. TensorDataset keeps
        # soft targets aligned with the corresponding clips during shuffling.
        teacher.eval().requires_grad_(False)
        tensors.append(torch.from_numpy(score(teacher, audio, motion)))
    generator = torch.Generator().manual_seed(meta["seed"] + meta["fold"])
    batches = DataLoader(TensorDataset(*tensors), batch_size=meta["batch"],
                         shuffle=True, generator=generator)
    valid = transform(data["audio"][val], data["context"][val], stats)
    weights = (1 / torch.bincount(labels).float()).to(DEVICE)
    optimizer = torch.optim.AdamW(net.parameters(), lr=.001, weight_decay=.0001)
    best, best_epoch = -1., 0
    history = []
    for epoch in range(1, meta["epochs"] + 1):
        net.train()
        losses = []
        for a, m, y, *targets in batches:
            optimizer.zero_grad(set_to_none=True)
            logits = net(a.to(DEVICE), m.to(DEVICE))
            soft = targets[0].to(DEVICE) if targets else None
            loss = student_loss(logits, y.to(DEVICE), weights, soft)
            if not torch.isfinite(loss):
                raise ValueError(f"Nonfinite loss in {stem.name}, epoch {epoch}")
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        predicted = score(net, *valid).argmax(axis=1)
        result = f1_score(data["y"][val], predicted, average="macro", zero_division=0)
        history.append(dict(epoch=epoch, train_loss=np.mean(losses), val_macro_f1=result))
        print(f"{stem.name} epoch {epoch}: validation macro F1 {result:.4f}", flush=True)
        if result > best:
            best, best_epoch = result, epoch
            state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        elif epoch - best_epoch >= 4:
            break
    tmp = stem.with_suffix(".tmp.pt")
    torch.save(dict(**meta, epoch=best_epoch, state=state,
                    stats={k: torch.as_tensor(v) for k, v in stats.items()}), tmp)
    pd.DataFrame(history).to_csv(stem.with_suffix(".csv"), index=False)
    tmp.replace(stem.with_suffix(".pt"))
    return state


def run_fold(data, blocks, fold, args, folder, digest):
    test = blocks == fold
    val = blocks == (fold + 1) % args.folds
    train = ~(test | val)
    stats = fit_stats(data["audio"][train], data["context"][train])
    print(f"Fold {fold}: train {train.sum()}, validation {val.sum()}, test {test.sum()}")
    results = []
    teacher = None
    for mode in (*BASELINES, "gated", "gated_kd"):
        # The two students start from identical weights and see identical batches.
        seed_all(args.seed + fold)
        baseline = mode in BASELINES
        original = baseline and args.folds == 4
        source = mf.OUT / f"seed{args.seed}" if original else folder
        stem = source / f"{mode}_fold{fold}"
        meta = dict(mode=mode, classes=mf.NAMES, fold=fold, seed=args.seed,
                    batch=args.batch, epochs=args.epochs, fingerprint=digest)
        if not original:
            meta["test_blocks"] = mf.GROUPS if args.folds == 4 else THREE_GROUPS
        if mode == "gated_kd":
            with teacher_file.open("rb") as f:
                teacher_hash = hashlib.file_digest(f, "sha256").hexdigest()
            meta.update(alpha=ALPHA, temperature=TEMPERATURE, teacher_hash=teacher_hash)
        if baseline:
            net = Detector(mode)
            net.head[-1] = nn.Linear(32, 4)
        else:
            net = GatedFusion()
        net.to(DEVICE)
        state = mf.completed_weights(stem, meta, stats)
        if state is None:
            if original:
                raise FileNotFoundError(f"Missing {stem}.pt. Finish python multifault.py train --resume first.")
            if baseline:
                state = mf.fit_model(net, data, train, val, stats, stem, meta)
            else:
                guide = teacher if mode == "gated_kd" else None
                state = train_student(net, guide, data, train, val, stats, stem, meta)
        net.load_state_dict(state)
        net.eval()
        if mode == "audio":
            teacher, teacher_file = net, stem.with_suffix(".pt")
        # Use the same within-session shifts as the existing fusion baseline.
        tag = mode if baseline else "fusion"
        frame = mf.test_predictions(net, data, test, stats, fold, tag)
        if not baseline:
            frame["model"] = frame["model"].map({"fusion": mode, "shifted": mode + "_shifted"})
        results.append(frame)
    return pd.concat(results, ignore_index=True)


def report(predictions, folder, n):
    counts = predictions.groupby("model").size()
    if len(counts) != 8 or not counts.eq(n).all():
        raise ValueError("Expected one out-of-fold prediction per clip and model.")
    mf.summarize(predictions, folder)
    rows = []
    for model, group in predictions.groupby("model"):
        for fold, part in [*group.groupby("fold"), ("pooled", group)]:
            true, pred = part.actual, part.predicted
            actual_fault, predicted_fault = true.ne("normal"), pred.ne("normal")
            rows.append(dict(model=model, fold=str(fold), n_clips=len(part),
                             correct=int(true.eq(pred).sum()),
                             accuracy=accuracy_score(true, pred),
                             binary_accuracy=accuracy_score(actual_fault, predicted_fault),
                             binary_fault_f1=f1_score(actual_fault, predicted_fault, zero_division=0)))
    metrics = pd.read_csv(folder / "summary.csv", dtype={"fold": str})
    table = pd.DataFrame(rows).merge(metrics, on=["model", "fold"], validate="one_to_one")
    table.to_csv(folder / "comparison.csv", index=False)
    pooled = table[table.fold.eq("pooled")].sort_values("macro_f1", ascending=False)
    print("\nPooled held-out scores:")
    print(pooled.round(4).to_string(index=False))
    print("Full comparison:", folder / "comparison.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folds", type=int, choices=[3, 4], default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch", type=int, default=32)
    args = parser.parse_args()
    if args.batch < 1 or args.epochs < 1:
        parser.error("Use positive batch and epoch counts.")
    if not hasattr(mf, "completed_weights"):
        parser.error("Install the updated multifault.py with --resume support beside this file.")
    folder = Path("distillation") / f"folds{args.folds}" / f"seed{args.seed}"
    folder.mkdir(parents=True, exist_ok=True)
    data, digest = load_data(mf.OUT / "data.npz")
    blocks = session_blocks(data, args.folds)
    print("Device:", DEVICE, "| Clips:", len(blocks), "| Folds:", args.folds)
    split = pd.DataFrame(dict(session=data["session"], test_fold=blocks, group=data["group"]))
    split.value_counts().rename("clips").reset_index().to_csv(folder / "sessions.csv", index=False)
    frames = [run_fold(data, blocks, fold, args, folder, digest) for fold in range(args.folds)]
    report(pd.concat(frames, ignore_index=True), folder, len(blocks))


if __name__ == "__main__":
    main()
