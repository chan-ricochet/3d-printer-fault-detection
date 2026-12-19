"""Replay a held-out clip from the prepared dataset with the matching fold's checkpoint."""
import argparse
from pathlib import Path
import numpy as np
from train import load_data, restore, score, transform


def predict(uid, folder=Path("models")):
    data, digest = load_data()
    idx = np.flatnonzero(data["uid"] == uid)
    if len(idx) != 1:
        raise ValueError("Choose a clip_uid from cache/audit.csv")
    fold = int(data["block"][idx[0]])
    for mode in ("audio", "motion", "fusion"):
        model, ck, stats = restore(folder / f"fold{fold}_{mode}.pt", digest)
        if ck["fold"] != fold or ck["mode"] != mode:
            raise ValueError("Wrong checkpoint")
        inputs = transform(data["audio"][idx], data["context"][idx], stats)
        logit = float(score(model, *inputs)[0])
        decision = "ALARM" if logit >= ck["threshold"] else "quiet"
        print(f'{mode:7s} score {logit:7.3f} | cutoff {ck["threshold"]:7.3f} | {decision}')
    print("Recorded condition:", "abnormal belt" if data["y"][idx[0]] else "normal motion")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("uid")
    parser.add_argument("--models", type=Path, default=Path("models"))
    args = parser.parse_args()
    predict(args.uid, args.models)
