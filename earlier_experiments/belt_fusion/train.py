"""Train the three prespecified models. Test predictions are made separately in evaluate.py."""
import argparse
import hashlib
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

MODES = ("audio", "motion", "fusion")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.set_num_threads(min(4, torch.get_num_threads()))


class Detector(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        if mode in ("audio", "fusion"):
            layers = []
            for n_in, n_out in [(1, 16), (16, 32), (32, 64)]:
                layers.extend([nn.Conv2d(n_in, n_out, 3, padding=1, bias=False),
                               nn.BatchNorm2d(n_out), nn.ReLU(), nn.MaxPool2d(2)])
            self.audio = nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten())
        if mode in ("motion", "fusion"):
            self.motion = nn.Sequential(nn.Linear(5, 16), nn.ReLU(), nn.Linear(16, 8), nn.ReLU())
        width = {"audio": 64, "motion": 8, "fusion": 72}[mode]
        self.head = nn.Sequential(nn.Linear(width, 32), nn.ReLU(), nn.Dropout(.25), nn.Linear(32, 1))

    def forward(self, audio, motion):
        branches = []
        if self.mode != "motion":
            branches.append(self.audio(audio))
        if self.mode != "audio":
            branches.append(self.motion(motion))
        return self.head(torch.cat(branches, dim=1)).squeeze(1)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def load_data(path=Path("cache/features.npz")):
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}, digest


def split(d, fold):
    # Rotate validation among fast blocks. Test block 0 is a fast-to-slow stress test.
    val_block = [1, 2, 3, 1][fold]
    val = d["block"] == val_block
    test = d["block"] == fold
    masks = (~(val | test), val, test)
    seen = set()
    for mask, expected in zip(masks, [8, 4, 4]):
        sessions = set(d["session"][mask])
        if seen & sessions or len(sessions) != expected or set(d["y"][mask]) != {0, 1}:
            raise ValueError(f"Invalid or overlapping session groups in fold {fold}")
        seen |= sessions
    return masks


def fit_stats(audio, context):
    median = np.nanmedian(context, axis=0)
    filled = np.where(np.isnan(context), median, context)
    if not np.isfinite(filled).all():
        raise ValueError("Check missing motion data in the training sessions.")
    return {"a_mean": audio.mean((0, 2), keepdims=True),
            "a_sd": audio.std((0, 2), keepdims=True).clip(min=1e-5),
            "median": median, "m_mean": filled.mean(0), "m_sd": filled.std(0).clip(min=1e-5)}


def transform(audio, context, stats):
    audio = (audio - stats["a_mean"]) / stats["a_sd"]
    context = np.where(np.isnan(context), stats["median"], context)
    motion = (context - stats["m_mean"]) / stats["m_sd"]
    return torch.as_tensor(audio[:, None], dtype=torch.float32), torch.as_tensor(motion, dtype=torch.float32)


def balanced_weights(y, sessions):
    # Each class contributes half the loss. Within a class, each recording contributes equally.
    weights = np.zeros(len(y), dtype="float32")
    for label in [0, 1]:
        ids = np.unique(sessions[y == label])
        for sid in ids:
            rows = (y == label) & (sessions == sid)
            weights[rows] = len(y) / (2 * len(ids) * rows.sum())
    return torch.from_numpy(weights)


@torch.inference_mode()
def score(model, audio, motion):
    model.eval()
    batches = []
    for a, m in zip(audio.split(32), motion.split(32)):
        batches.append(model(a.to(DEVICE), m.to(DEVICE)).cpu())
    return torch.cat(batches).numpy()  # logits, larger means stronger evidence for a fault


def recall_threshold(y, logits, target=.90):
    # Select the largest threshold that catches at least ceil(target * n_fault) validation faults.
    positive = np.sort(logits[y == 1])[::-1]
    return float(positive[int(np.ceil(target * len(positive))) - 1])


def train_one(d, digest, fold, mode, out, seed, epochs, batch):
    seed_all(seed + fold)
    train, val, _ = split(d, fold)
    stats = fit_stats(d["audio"][train], d["context"][train])
    a, m = transform(d["audio"][train], d["context"][train], stats)
    va, vm = transform(d["audio"][val], d["context"][val], stats)
    labels = torch.tensor(d["y"][train], dtype=torch.float32)
    weights = balanced_weights(d["y"][train], d["session"][train])
    generator = torch.Generator().manual_seed(seed + fold)
    loader = DataLoader(TensorDataset(a, m, labels, weights), batch_size=batch,
                        shuffle=True, generator=generator, num_workers=0)
    model = Detector(mode).to(DEVICE)
    optim = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
    criterion = nn.BCEWithLogitsLoss(reduction="none")
    history = []
    best_auc = -1
    best_epoch = 0
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.
        for x, c, y, w in loader:
            optim.zero_grad(set_to_none=True)
            logits = model(x.to(DEVICE), c.to(DEVICE))
            loss = (criterion(logits, y.to(DEVICE)) * w.to(DEVICE)).mean()
            loss.backward()
            optim.step()
            total += loss.item() * len(y)
        scores = score(model, va, vm)
        auc = float(roc_auc_score(d["y"][val], scores))
        history.append(dict(epoch=epoch, train_loss=total / len(labels), val_auc=auc))
        print(f"fold {fold} {mode:6s} epoch {epoch:2d} loss {total/len(labels):.4f} val AUROC {auc:.4f}", flush=True)
        if auc > best_auc:
            best_epoch, best_auc = epoch, auc
            threshold = recall_threshold(d["y"][val], scores)
            checkpoint = dict(mode=mode, fold=fold, seed=seed, epoch=epoch, val_auc=auc,
                              threshold=threshold, fingerprint=digest,
                              stats={k: torch.as_tensor(v) for k, v in stats.items()},
                              state={k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
        elif epoch - best_epoch >= 4:
            break
    out.mkdir(exist_ok=True, parents=True)
    name = f"fold{fold}_{mode}"
    pd.DataFrame(history).to_csv(out / f"{name}.csv", index=False)
    tmp = out / f"{name}.tmp"
    torch.save(checkpoint, tmp)
    tmp.replace(out / f"{name}.pt")


def restore(path, digest):
    ck = torch.load(path, weights_only=True, map_location="cpu")
    if ck["fingerprint"] != digest:
        raise ValueError(f"{path} was trained on a different cache. Retrain.")
    model = Detector(ck["mode"]).to(DEVICE)
    model.load_state_dict(ck["state"])
    model.eval()
    return model, ck, {k: v.numpy() for k, v in ck["stats"].items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=Path("models"))
    parser.add_argument("--fold", type=int, choices=range(4))
    parser.add_argument("--mode", choices=MODES)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch < 1:
        parser.error("Use positive epochs and batch size.")
    data, fingerprint = load_data()
    print("Device:", DEVICE)
    for k in range(4) if args.fold is None else [args.fold]:
        for model_name in MODES if args.mode is None else [args.mode]:
            train_one(data, fingerprint, k, model_name, args.out, args.seed, args.epochs, args.batch)
    print("Training finished. Evaluate once all 12 checkpoints are ready.")
