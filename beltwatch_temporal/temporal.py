"""Causal SSLAM score fusion. Run directly for the archived comparison."""
import argparse
from collections import deque
from statistics import median
from pathlib import Path

import numpy as np
import pandas as pd

from benchmark import HERE, PUBLISHED, FAULTS, metrics, score_views, split


class PrintMonitor:
    """One instance per print. Feed observations in order, never feed labels."""
    def __init__(self, window=15, current_weight=0.5, reset_at_gap=False):
        if window < 1 or not 0 < current_weight <= 1:
            raise ValueError("Invalid history settings")
        self.history = deque(maxlen=window)
        self.weight = current_weight
        self.last = None
        self.reset_at_gap = reset_at_gap

    def update(self, ordinal, score):
        if not np.isfinite(score) or score < 0:
            raise ValueError("Expected finite nonnegative distance ratio")
        if self.last is not None:
            if ordinal <= self.last:
                raise ValueError("Repeated or out-of-order clip")
            if self.reset_at_gap and ordinal != self.last + 1:
                self.history.clear()
        prior = median(self.history) if self.history else score
        self.last = ordinal
        self.history.append(score)
        # A strong current observation can trigger immediately even after a quiet run.
        return max(score / 1.35, self.weight * score + (1 - self.weight) * prior)


def smooth(scores, sessions, **settings):
    out = pd.Series(index=scores.index, dtype=float)
    for _, group in scores.groupby(sessions):
        monitor = PrintMonitor(**settings)
        ordered = sorted((int(uid.rsplit('_clip', 1)[1]), uid) for uid in group.index)
        for ordinal, uid in ordered:
            out.at[uid] = monitor.update(ordinal, group.at[uid])
    if out.isna().any():
        raise ValueError("Missing session")
    return out


def evaluate(test, scores, folder):
    folder.mkdir(exist_ok=True)
    truth = test.fault_mode.ne("none")
    rows = []
    for scope in ["overall", *FAULTS]:
        keep = test.fault_mode.isin(["none", scope]) if scope != "overall" else truth.index.isin(test.index)
        for method, values in scores.items():
            y, s = truth[keep], values[keep]
            stats = metrics(y, s)
            tp = int(y.sum()) - stats["missed"]
            tn = int((~y).sum()) - stats["fp"]
            rows.append(dict(scope=scope, method=method, n=len(y), tp=tp, tn=tn,
                             accuracy=(tp + tn) / len(y), **stats))
    table = pd.DataFrame(rows)
    table.to_csv(folder / "metrics.csv", index=False)
    print(table[table.scope == "overall"].round(5).to_string(index=False))
    detail = test[["release_session_id", "fault_mode", "events"]].join(scores)
    detail = detail.join((scores > 1).add_suffix("_alarm"))
    detail.to_csv(folder / "predictions.csv")
    changed = detail.context_alarm != detail.temporal_context_alarm
    detail.loc[changed].to_csv(folder / "changes.csv")
    alarms = (scores > 1).groupby(test.release_session_id).sum()
    alarms.insert(0, "clips", test.groupby("release_session_id").size())
    alarms.to_csv(folder / "alarms_by_session.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", action="store_true")
    parser.add_argument("--logs", action="store_true")
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--out", type=Path, help="Override the default replay or raw output folder")
    args = parser.parse_args()
    if args.batch < 1:
        parser.error("Use a positive batch size")
    train, test = split()
    full = pd.concat([train, test])
    if args.logs:
        from telemetry import recompute
        events = recompute(full, args.root)
        train = train.assign(events=events.reindex(train.index))
        test = test.assign(events=events.reindex(test.index))
    distances = pd.read_csv(HERE / "published_scores.csv", index_col="clip_uid")
    if not distances.index.is_unique or set(distances.index) != set(test.index):
        raise ValueError("Check published score IDs")
    thresholds = PUBLISHED
    if args.raw:
        from extract import raw_scores
        raw, thresholds = raw_scores(full, len(train), args.root, HERE / "cache", args.batch)
        print("Maximum deviations from published distances", (raw - distances).abs().max())
        distances = raw
    folder = args.out or HERE / (("fresh" if args.raw else "replay") + ("_logs" if args.logs else ""))
    folder.mkdir(parents=True, exist_ok=True)
    pd.Series(thresholds, name="threshold").to_csv(folder / "thresholds.csv")
    scores = score_views(distances.loc[test.index], thresholds, train.events, test.events)
    scores["rear"] = distances.near_only / thresholds["near_only"]
    sessions = test.release_session_id
    sweep = []
    for view in ["context", "fixed_control", "reference"]:
        values = scores[view]
        scores["temporal_" + view] = smooth(values, sessions)
        scores["contiguous_" + view] = smooth(values, sessions, reset_at_gap=True)
        for window in [3, 7, 15]:
            for weight in [1/3, 0.5]:
                result = smooth(values, sessions, window=window, current_weight=weight)
                sweep.append(dict(view=view, window=window, weight=weight,
                                  **metrics(test.fault_mode.ne("none"), result)))
    pd.DataFrame(sweep).to_csv(folder / "sensitivity.csv", index=False)
    evaluate(test, scores, folder)
    print("Output", folder)


if __name__ == "__main__":
    main()
