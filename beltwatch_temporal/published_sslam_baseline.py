"""Published residual SSLAM baseline on BeltWatch Full's identical held-out folds.

Use the actual residual embedding 1-NN distances and healthy 95th-percentile
leave-one-out thresholds already computed by full_dataset.py.
"""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, f1_score, precision_score, recall_score
from temporal import smooth

SID = "release_session_id"
COUNTS = {"none": 4766, "belt_tension_abnormal": 2352,
          "extruder_cogging_or_no_extrusion": 1052, "toolhead_collision": 897}


def read_results(path):
    if path.is_file():
        with ZipFile(path) as archive:
            data = pd.read_csv(archive.open("predictions.csv"))
            info = json.loads(archive.read("run_info.json"))
    else:
        data = pd.read_csv(path / "predictions.csv")
        info = json.loads((path / "run_info.json").read_text(encoding="utf-8"))
    return data, info


def validate(data, info):
    if (not info.get("complete") or info.get("model") != "temporal_sslam_telemetry"
            or info.get("reference_quantile") != .95
            or info.get("audio_channels") != ["ch1", "ch2"]):
        raise ValueError("Expected a completed BeltWatch Full paired-channel run.")
    if (len(data) != 9067 or not data.clip_uid.is_unique
            or data.fault_mode.value_counts().to_dict() != COUNTS
            or data[SID].nunique() != 41
            or not data.groupby(SID).fold.nunique().eq(1).all()
            or set(data.fold) != set(range(4))):
        raise ValueError("Expected all 9067 unique clips in four session-disjoint folds.")
    if (not np.isfinite(data[["residual_distance", "temporal_score"]]).all().all()
            or data.residual_distance.lt(0).any()
            or not data.alarm.eq(data.temporal_score.gt(1)).all()):
        raise ValueError("Invalid source distances or decisions.")
    thresholds = {}
    for fold in info["folds"]:
        k = fold["fold"]
        heldout = data[data.fold.eq(k)]
        train = data[data.fold.ne(k) & data.fault_mode.eq("none")]
        if (len(heldout) != fold["test_clips"] or len(train) != fold["train_clips"]
                or train[SID].nunique() != fold["train_sessions"]
                or set(train[SID]) & set(heldout[SID])):
            raise ValueError(f"Invalid reference bank for fold {k}")
        thresholds[k] = float(fold["residual_threshold"])
    if set(thresholds) != set(range(4)) or any(
            not np.isfinite(v) or v <= 0 for v in thresholds.values()):
        raise ValueError("Missing or invalid healthy reference thresholds.")
    return thresholds


def metrics(data, score_col):
    target = data.fault_mode.ne("none")
    score = data[score_col]
    alarm = score.gt(1)
    tp = int((target & alarm).sum())
    tn = int((~target & ~alarm).sum())
    fp = int((~target & alarm).sum())
    fn = int((target & ~alarm).sum())
    return dict(n=len(data), tp=tp, tn=tn, fp=fp, fn=fn,
                accuracy=(tp + tn)/len(data), auroc=roc_auc_score(target, score),
                pauc=roc_auc_score(target, score, max_fpr=.10),
                f1=f1_score(target, alarm, zero_division=0),
                precision=precision_score(target, alarm, zero_division=0),
                recall=recall_score(target, alarm, zero_division=0),
                fpr=fp/(fp+tn))


def ablations(data, info):
    """Rebuild the decision rules from the same held-out distances for each clip."""
    indexed = data.set_index("clip_uid")
    thresholds = pd.DataFrame(info["folds"]).set_index("fold").rear_threshold
    rear = indexed.rear_distance / indexed.fold.map(thresholds)
    residual = indexed.baseline_score
    scores = pd.DataFrame({
        "rear": rear,
        "reference": residual,
        "margin_only": residual / 1.05,
        "fixed_control": (.75 * residual + .25 * rear) / 1.05,
        "context": indexed.context_score,
    })
    if not np.isfinite(scores.to_numpy()).all():
        raise ValueError("Check rear thresholds and saved distances.")
    for view in ("reference", "fixed_control", "context"):
        scores["temporal_" + view] = smooth(scores[view], indexed[SID])
        scores["contiguous_" + view] = smooth(scores[view], indexed[SID], reset_at_gap=True)
    if not np.allclose(scores.temporal_context, indexed.temporal_score):
        raise ValueError("The saved run uses a different history rule or clip order.")
    table = indexed[["fault_mode"]].join(scores)
    rows = []
    for scope in ["overall", *COUNTS]:
        if scope == "none":
            continue
        part = table if scope == "overall" else table[table.fault_mode.isin(["none", scope])]
        for method in scores:
            rows.append(dict(scope=scope, method=method, **metrics(part, method)))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path(__file__).resolve().parent / "work/results",
                        help="Completed results folder or Full_Results.zip")
    parser.add_argument("--output", type=Path, default=Path("published_sslam_results"))
    args = parser.parse_args()
    data, info = read_results(args.results)
    thresholds = validate(data, info)
    # Published residual view: rear embedding - 0.5 * front embedding.
    # D is the Euclidean nearest healthy reference distance from that view.
    # The paper's label-free threshold is the healthy LOO distance's q95.
    data["baseline_threshold"] = data.fold.map(thresholds)
    data["baseline_score"] = data.residual_distance / data.baseline_threshold
    data["baseline_alarm"] = data.baseline_score.gt(1)
    models = {"published_residual_sslam": "baseline_score",
              "temporal_sslam_telemetry": "temporal_score"}
    scopes = {"overall": data}
    for fault in COUNTS:
        if fault != "none":
            scopes[fault] = data[data.fault_mode.isin(["none", fault])]
    comparison = pd.DataFrame([
        dict(scope=scope, model=name, **metrics(part, score))
        for scope, part in scopes.items() for name, score in models.items()
    ])
    by_fold = pd.DataFrame([
        dict(fold=fold, model=name, **metrics(part, score))
        for fold, part in data.groupby("fold") for name, score in models.items()
    ])
    by_session = data.groupby([SID, "fault_mode", "fold"]).agg(
        n=("clip_uid", "size"), baseline_alarms=("baseline_alarm", "sum"),
        temporal_alarms=("alarm", "sum")).reset_index()
    controls = ablations(data, info)
    args.output.mkdir(parents=True, exist_ok=True)
    controls.to_csv(args.output / "ablations.csv", index=False)
    comparison.to_csv(args.output / "comparison.csv", index=False)
    by_fold.to_csv(args.output / "by_fold.csv", index=False)
    by_session.to_csv(args.output / "by_session.csv", index=False)
    data.to_csv(args.output / "predictions.csv", index=False)
    print(comparison[comparison.scope.eq("overall")].round(6).to_string(index=False))
    print("Results:", args.output.resolve())


if __name__ == "__main__":
    main()
