"""Reproduce the 600-clip Run 21 comparison or compute SSLAM distances from WAVs."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, f1_score, precision_score, recall_score

HERE = Path(__file__).resolve().parent
PUBLISHED = {"residual_view": 1.714648962020874, "near_only": 1.833893060684204}
FAULTS = ["belt_tension_abnormal", "extruder_cogging_or_no_extrusion", "toolhead_collision"]


def split():
    df = pd.read_csv(HERE / "split.csv").set_index("clip_uid")
    train = df[df.split == "train"]
    test = df[df.split == "test"]
    if (len(df) != 1600 or not df.index.is_unique or len(train) != 1000 or len(test) != 600
            or not train.fault_mode.eq("none").all()
            or test.fault_mode.value_counts().to_dict() != {"none": 300, **dict.fromkeys(FAULTS, 100)}
            or train.release_session_id.nunique() != 16 or test.release_session_id.nunique() != 25
            or set(train.release_session_id) & set(test.release_session_id)):
        raise ValueError("Restore the bundled seed 13711 split.")
    return train, test


def score_views(distances, thresholds, training_events, events):
    # Audio distances are scaled by each view's healthy LOO 95th percentile.
    median = training_events.median()
    if not np.isfinite(median) or median <= 0:
        raise ValueError("Expected valid training event counts")
    activity = np.sqrt((events.fillna(median) / median).clip(0, 4))
    residual = distances.residual_view / thresholds["residual_view"]
    rear = distances.near_only / thresholds["near_only"]
    # Prefer the residual view in atypical conditions. Allow a larger margin
    # when rapid transitions could account for louder or less usual sound.
    weight = .25 / (1 + (activity - 1).abs())
    result = pd.DataFrame(index=events.index)
    result["reference"] = residual
    result["margin_only"] = residual / 1.05
    result["fixed_control"] = (.75 * residual + .25 * rear) / 1.05
    result["context"] = ((1 - weight) * residual + weight * rear) / (1 + .05 * activity)
    if not np.isfinite(result.to_numpy()).all():
        raise ValueError("Missing or non-finite score")
    return result


def metrics(y, score):
    alarm = score > 1
    return dict(auroc=roc_auc_score(y, score), pauc=roc_auc_score(y, score, max_fpr=.10),
                f1=f1_score(y, alarm), precision=precision_score(y, alarm, zero_division=0),
                recall=recall_score(y, alarm), fpr=alarm[~y].mean(),
                fp=int(alarm[~y].sum()), missed=int((~alarm[y]).sum()))


def report(scores, test, output):
    truth = test.fault_mode.ne("none")
    rows = []
    for scope in ["overall", *FAULTS]:
        keep = np.ones(len(test), dtype=bool) if scope == "overall" else test.fault_mode.isin(["none", scope])
        for method in scores.columns:
            rows.append(dict(scope=scope, method=method, **metrics(truth[keep], scores.loc[keep, method])))
    table = pd.DataFrame(rows)
    table.to_csv(output / "metrics.csv", index=False)
    print(table[table.scope == "overall"].round(6).to_string(index=False))
    detail = test[["release_session_id", "fault_mode", "events"]].join(scores)
    for name in scores:
        detail[name + "_alarm"] = scores[name] > 1
    detail.to_csv(output / "predictions.csv")
    change = detail[detail.reference_alarm != detail.context_alarm]
    change.to_csv(output / "changed_decisions.csv")
    print("Changed decisions:", len(change))
    if len(change):
        print(change.groupby(["fault_mode", "release_session_id", "context_alarm"]).size())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", action="store_true", help="Extract paired embeddings locally")
    parser.add_argument("--logs", action="store_true", help="Recompute events from synchronized CSVs")
    parser.add_argument("--root", type=Path, default=Path("."), help="BeltWatch project folder")
    parser.add_argument("--batch", type=int, default=2, help="CH1/CH2 pairs per inference batch")
    args = parser.parse_args()
    if args.batch < 1:
        parser.error("--batch must be positive")
    train, test = split()
    if args.logs:
        from telemetry import recompute
        counts = recompute(pd.concat([train, test]), args.root)
        train = train.assign(events=counts.loc[train.index])
        test = test.assign(events=counts.loc[test.index])
    published = pd.read_csv(HERE / "published_scores.csv").set_index("clip_uid")
    if not published.index.is_unique or set(published.index) != set(test.index):
        raise ValueError("Published score IDs do not agree with the split")
    published = published.loc[test.index]
    output = HERE / ("raw_results" if args.raw else "replay_results")
    output.mkdir(exist_ok=True)
    if args.raw:
        from extract import raw_scores
        distances, thresholds = raw_scores(pd.concat([train, test]), len(train), args.root,
                                           HERE / "cache", args.batch)
        distances.to_csv(output / "raw_distances.csv")
        print("Maximum absolute deviation from published audio scores:")
        print((distances - published).abs().max())
    else:
        print("Replay using authors' frozen SSLAM distances")
        distances, thresholds = published, PUBLISHED
    print("Training thresholds:", thresholds)
    if args.raw:
        pd.Series(thresholds, name="threshold").to_csv(output / "thresholds.csv")
    print("Healthy median transitions:", train.events.median(), "Missing test counts:", test.events.isna().sum())
    scores = score_views(distances, thresholds, train.events, test.events)
    report(scores, test, output)
    print("Results:", output)


if __name__ == "__main__":
    main()
