"""Metrics, session bootstrap, verdicts, figures and the auto-generated report.

Test windows from all folds are pooled; each session is a test session in
exactly one fold. AUCs use per-fold z-scores (standardised on validation
normal windows) so scores from different fold models are comparable. Decisions
use each fold's own threshold, chosen on validation sessions at the target
recall over the soft fault families.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from .config import Paths

REFERENCE = {"B": "A_knn", "LF": "A_knn", "D": "A_knn", "DA": "A_knn", "P": "A_knn", "C": "A_ae"}
MULTIMODAL = ["B", "C", "D", "DA", "LF"]


def auc(neg: np.ndarray, pos: np.ndarray) -> float:
    if len(neg) == 0 or len(pos) == 0:
        return float("nan")
    r = rankdata(np.r_[neg, pos])
    return float((r[len(neg):].sum() - len(pos) * (len(pos) + 1) / 2) / (len(neg) * len(pos)))


def pauc(neg: np.ndarray, pos: np.ndarray, max_fpr: float) -> float:
    if len(neg) == 0 or len(pos) == 0:
        return float("nan")
    from sklearn.metrics import roc_auc_score
    y = np.r_[np.zeros(len(neg)), np.ones(len(pos))]
    return float(roc_auc_score(y, np.r_[neg, pos], max_fpr=max_fpr))


def load_scores(paths: Paths, win: pd.DataFrame) -> dict[tuple[str, str], pd.DataFrame]:
    z = np.load(paths.results / "test_scores.npz")
    keys = sorted({k.rsplit("|", 1)[0] for k in z.files})
    out = {}
    for key in keys:
        model, cond = key.split("|")
        df = pd.DataFrame({c: z[f"{key}|{c}"] for c in ("fold", "win", "score", "z", "decision")})
        metadata = win[["win", "session", "fault_mode", "label", "gcode_group", "transition_count", "clip_uid"]]
        out[(model, cond)] = df.join(metadata.set_index("win"), on="win")
    return out


class Evaluator:
    def __init__(self, cfg: dict, win: pd.DataFrame):
        self.cfg = cfg
        self.ec = cfg["evaluation"]
        self.window_h = cfg["audio"]["window_s"] / 3600
        fam_groups = win[win.fault_mode != "none"].groupby("fault_mode").gcode_group.unique()
        self.fam_groups = {k: set(v) for k, v in fam_groups.items()}
        self.families = sorted(self.fam_groups)
        self.bins = self.ec["transition_bins"]

    def metrics(self, d: pd.DataFrame, light: bool = False) -> dict:
        ec = self.ec
        nrm = d[d.label == "normal"]
        out = {"n_normal_windows": len(nrm),
               "far_per_h": nrm.decision.sum() / max(len(nrm) * self.window_h, 1e-12)}
        soft = d[(d.label == "anomaly") & d.fault_mode.isin(ec["recall_families"])]
        out["soft_recall"] = soft.decision.mean() if len(soft) else np.nan
        out["soft_auc"] = auc(nrm.z.values, soft.z.values)
        if not light:
            out["soft_pauc"] = pauc(nrm.z.values, soft.z.values, ec["pauc_max_fpr"])
        for fam in self.families:
            a = d[(d.label == "anomaly") & (d.fault_mode == fam)]
            matched = nrm[nrm.gcode_group.isin(self.fam_groups[fam])]
            out[f"{fam}|recall"] = a.decision.mean() if len(a) else np.nan
            out[f"{fam}|auc_all_normals"] = auc(nrm.z.values, a.z.values)
            out[f"{fam}|auc_matched_gcode"] = auc(matched.z.values, a.z.values)
            out[f"{fam}|n_matched_normal"] = len(matched)
        cut = pd.cut(nrm.transition_count, self.bins, right=False)
        for b, g in nrm.groupby(cut, observed=False):
            out[f"far_per_h|transitions {b.left}-{b.right - 1 if b.right < 1e5 else '+'}"] = (
                g.decision.sum() / (len(g) * self.window_h) if len(g) else np.nan)
        if light:
            return out
        clip = d[d.label != "excluded"].groupby("clip_uid").agg(z=("z", "mean"), label=("label", "first"),
                                                               fault_mode=("fault_mode", "first"))
        cn = clip[clip.label == "normal"].z.values
        cs = clip[(clip.label == "anomaly") & clip.fault_mode.isin(ec["recall_families"])].z.values
        out["clip_soft_auc"] = auc(cn, cs)
        return out

    def bootstrap_diff(self, a: pd.DataFrame, b: pd.DataFrame, keys: list[str], reps: int, seed: int) -> dict:
        """Paired session bootstrap of metric(a) - metric(b) on the same windows."""
        rng = np.random.default_rng(seed)
        a = a.set_index("win"); b = b.set_index("win").loc[a.index]
        strata = a.groupby(a.fault_mode).session.unique()
        by_ses = {s: np.where(a.session.values == s)[0] for s in a.session.unique()}
        pa, pb = self.metrics(a.reset_index(), True), self.metrics(b.reset_index(), True)
        point = {k: pa[k] - pb[k] for k in keys}
        draws = {k: [] for k in keys}
        for _ in range(reps):
            idx = np.concatenate([by_ses[s] for st in strata for s in rng.choice(st, len(st), replace=True)])
            ma, mb = self.metrics(a.iloc[idx].reset_index(), True), self.metrics(b.iloc[idx].reset_index(), True)
            for k in keys:
                draws[k].append(ma[k] - mb[k])
        out = {}
        for k in keys:
            v = np.asarray(draws[k], float)
            v = v[np.isfinite(v)]
            lo, hi = (np.percentile(v, [2.5, 97.5]) if len(v) else (np.nan, np.nan))
            out[k] = {"diff": point[k], "ci_lo": float(lo), "ci_hi": float(hi)}
        return out


def evaluate(cfg: dict, paths: Paths) -> None:
    win = pd.read_csv(paths.features / "windows.csv")
    scores = load_scores(paths, win)
    ev = Evaluator(cfg, win)
    ec = cfg["evaluation"]
    reps, seed = ec["bootstrap_reps"], cfg["folds"]["seed"]

    rows = [{"model": m, "condition": c, **ev.metrics(d)} for (m, c), d in scores.items()]
    table = pd.DataFrame(rows).sort_values(["condition", "model"])
    table.to_csv(paths.results / "metrics.csv", index=False)

    fam_keys = [f"{f}|{k}" for f in ev.families for k in ("auc_matched_gcode", "auc_all_normals")]
    keys = ["soft_auc", "far_per_h", "soft_recall"] + fam_keys
    tr_keys = [k for k in table.columns if k.startswith("far_per_h|transitions")]
    comps = []

    def compare(m, cm, r, cr, question, extra=()):
        res = ev.bootstrap_diff(scores[(m, cm)], scores[(r, cr)], keys + list(extra), reps, seed)
        for k, v in res.items():
            comps.append({"question": question, "model": f"{m}[{cm}]", "reference": f"{r}[{cr}]",
                          "metric": k, **v})

    for m in MULTIMODAL + ["P"]:
        compare(m, "clean", REFERENCE[m], "clean", "1 multimodal vs audio-only", tr_keys)
    for m in ["B", "C", "D", "DA", "LF"]:
        compare(m, "clean", "P", "clean", "2 multimodal vs commands-only")
    for m in ["B", "C", "D", "DA"]:
        compare(m, "clean", "LF", "clean", "3 conditioning vs adding scores")
    for m in ["B", "C", "D", "DA", "LF", "P"]:
        compare(m, "clean", m, "shuffle_session", "4 true timing vs within-session shuffle")
        compare(m, "clean", m, "shuffle_global", "4b true timing vs global shuffle")
    comp = pd.DataFrame(comps)
    comp.to_csv(paths.results / "comparisons.csv", index=False)

    verdicts = make_verdicts(table, comp, ev, ec, cfg["evaluation"].get("min_auc_gain", 0.01))
    verdicts.to_csv(paths.results / "verdicts.csv", index=False)
    figures(cfg, paths, table, ev)
    write_report(cfg, paths, table, comp, verdicts, ev)


def _ci(comp, q, model, ref, metric):
    r = comp[(comp.question == q) & (comp.model == model) & (comp.reference == ref) & (comp.metric == metric)]
    return None if r.empty else r.iloc[0]


def _sig(row, higher_is_better=True, min_gain=0.0) -> str:
    if row is None or not np.isfinite(row.ci_lo):
        return "n/a"
    if higher_is_better:
        if row.ci_lo > 0:
            return "better" if row["diff"] >= min_gain else "better (negligible)"
        if row.ci_hi < 0:
            return "worse" if -row["diff"] >= min_gain else "worse (negligible)"
        return "no clear difference"
    return "better" if row.ci_hi < 0 else ("worse" if row.ci_lo > 0 else "no clear difference")


def make_verdicts(table, comp, ev, ec, min_gain=0.01) -> pd.DataFrame:
    clean = table[table.condition == "clean"].set_index("model")
    rows = []
    for fam in ev.families:
        key = f"{fam}|auc_matched_gcode"
        normals = "matched G-code"
        if not np.isfinite(clean[key]).any():
            key, normals = f"{fam}|auc_all_normals", "all (no normal session shares this G-code)"
        p_auc = clean.loc["P", key] if "P" in clean.index else np.nan
        for m in MULTIMODAL:
            ref = REFERENCE[m]
            r1 = _ci(comp, "1 multimodal vs audio-only", f"{m}[clean]", f"{ref}[clean]", key)
            r2 = _ci(comp, "2 multimodal vs commands-only", f"{m}[clean]", "P[clean]", key)
            r3 = _ci(comp, "3 conditioning vs adding scores", f"{m}[clean]", "LF[clean]", key)
            r4 = _ci(comp, "4 true timing vs within-session shuffle", f"{m}[clean]", f"{m}[shuffle_session]", key)
            rows.append({
                "fault_family": fam, "compared_with_normals": normals, "model": m, "audio_reference": ref,
                "auc_model": clean.loc[m, key], "auc_audio": clean.loc[ref, key], "auc_commands_only": p_auc,
                "protocol_detectable": bool(p_auc > ec["leakage_auc_flag"]),
                "vs_audio": _sig(r1, True, min_gain), "vs_audio_diff": None if r1 is None else round(r1["diff"], 4),
                "vs_audio_ci": None if r1 is None else f"[{r1.ci_lo:.3f}, {r1.ci_hi:.3f}]",
                "vs_commands_only": _sig(r2, True, min_gain),
                "vs_adding_scores": _sig(r3, True, min_gain) if m != "LF" else "-",
                "timing_matters": _sig(r4, True, min_gain),
            })
    v = pd.DataFrame(rows)

    def claim(r):
        if r.vs_audio != "better":
            return "no evidence multimodal beats audio"
        if r.protocol_detectable and r.timing_matters != "better":
            return "gain likely from session/protocol information in the commands"
        if r.protocol_detectable:
            return "beats audio; commands alone also detect this protocol, so interpret with care"
        if r.timing_matters != "better":
            return "beats audio, but not via moment-to-moment command timing"
        return "beats audio using time-aligned commands"
    v["interpretation"] = v.apply(claim, axis=1)
    return v


def figures(cfg, paths, table, ev) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    clean = table[table.condition == "clean"].set_index("model")
    models = [m for m in ["A_knn", "A_ae", "P", "LF", "B", "C", "D", "DA"] if m in clean.index]
    tr_cols = [c for c in table.columns if c.startswith("far_per_h|transitions")]
    # Methods:
    # 1. Pool test windows from all folds; each fold's threshold gives 90% validation recall on soft faults.
    # 2. Split normal test windows by the number of command transitions in the window.
    # 3. False alarms per hour = alarmed normal windows / hours of normal windows in that bin.
    fig, ax = plt.subplots(figsize=(8, 4))
    w = 0.8 / len(models)
    for i, m in enumerate(models):
        ax.bar(np.arange(len(tr_cols)) + i * w, clean.loc[m, tr_cols].values.astype(float), w, label=m)
    ax.set_xticks(np.arange(len(tr_cols)) + 0.4 - w / 2)
    ax.set_xticklabels([c.split("|")[1] for c in tr_cols])
    ax.set_ylabel("False alarms per hour"); ax.set_xlabel("Command transitions in the 1 s window")
    ax.legend(ncol=4, fontsize=8, frameon=False)
    fig.tight_layout(); fig.savefig(paths.results / "far_by_transitions.png", dpi=150); plt.close(fig)

    # Methods:
    # 1. Context is shifted by s seconds relative to the audio for validation and test windows.
    # 2. Threshold re-chosen on shifted validation; soft-fault AUC from pooled test z-scores.
    shift_rows = table[table.condition.str.startswith("shift_") | (table.condition == "clean")].copy()
    shift_rows["s"] = shift_rows.condition.map(lambda c: 0.0 if c == "clean" else float(c.split("_")[1]))
    fig, ax = plt.subplots(figsize=(6, 4))
    for m in ["P", "B", "C", "D", "DA", "LF"]:
        d = shift_rows[shift_rows.model == m].sort_values("s")
        if len(d) > 1:
            ax.plot(d.s, d.soft_auc, marker="o", label=m)
    for m in ["A_knn", "A_ae"]:
        if m in clean.index:
            ax.axhline(clean.loc[m, "soft_auc"], ls="--", lw=1, color="grey")
            ax.text(ax.get_xlim()[1] if ax.lines else 2, clean.loc[m, "soft_auc"], m, fontsize=7, va="bottom", ha="right")
    ax.set_xlabel("Command shift relative to audio (s)"); ax.set_ylabel("Soft-fault AUC")
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout(); fig.savefig(paths.results / "auc_vs_shift.png", dpi=150); plt.close(fig)

    diag_path = paths.results / "consistency_vs_shift.json"
    if diag_path.is_file():
        diag = pd.DataFrame(json.loads(diag_path.read_text()))
        diag = diag[diag.condition.str.startswith("shift_") | (diag.condition == "clean")].copy()
        diag["s"] = diag.condition.map(lambda c: 0.0 if c == "clean" else float(c.split("_")[1]))
        g = diag.groupby("s").d_error_normal_test.mean()
        # Methods:
        # 1. Model D predicts the command context from audio on normal test windows.
        # 2. Error uses the residual scale of the true alignment; a minimum away from 0 s means misalignment.
        fig, ax = plt.subplots(figsize=(5, 3.5))
        ax.plot(g.index, g.values, marker="o")
        ax.set_xlabel("Command shift relative to audio (s)"); ax.set_ylabel("Audio-to-command error (normal windows)")
        fig.tight_layout(); fig.savefig(paths.results / "alignment_consistency_curve.png", dpi=150); plt.close(fig)


def _md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        cells = [f"{v:.3f}" if isinstance(v, float) else str(v) for v in r.values]
        lines.append("| " + " | ".join(c.replace("|", "\\|") for c in cells) + " |")
    return "\n".join(lines)


def write_report(cfg, paths, table, comp, verdicts, ev) -> None:
    clean = table[table.condition == "clean"]
    cols = ["model", "soft_auc", "soft_pauc", "soft_recall", "far_per_h", "clip_soft_auc"] + \
           [f"{f}|auc_matched_gcode" for f in ev.families]
    main = comp[(comp.question == "1 multimodal vs audio-only") &
                comp.metric.isin(["soft_auc", "far_per_h"])][["model", "reference", "metric", "diff", "ci_lo", "ci_hi"]]
    checks = []
    for f in sorted(paths.checks.glob("*.json")):
        try:
            d = json.loads(f.read_text())
            if "checks" in d:
                checks += [{"stage": d["stage"], **c} for c in d["checks"]]
        except Exception:
            pass
    txt = [
        "# ASD3DP audio + commands: results", "",
        "Generated automatically by `python -m asd3dp_mm report`. All models were trained on normal windows only. "
        f"Thresholds give {cfg['evaluation']['recall_target']:.0%} recall on validation-session soft faults "
        "(belt and extruder). Check actual test recall for each model. far_per_h counts flagged normal "
        "one-second windows per hour of selected normal audio. Consecutive flags count individually. "
        "clip_soft_auc averages retained windows only, using fault annotations to exclude inactive windows. "
        "This analysis uses a custom split and labeled validation faults. It is separate from the paper benchmark.", "",
        "## Verdicts per fault family", "",
        "`protocol_detectable` means the commands-only model alone separates that fault family from normal "
        f"(AUC > {cfg['evaluation']['leakage_auc_flag']}), so its commands differ from the matched normal sessions.", "",
        _md(verdicts.drop(columns=["audio_reference"])), "",
        "## Main comparison: multimodal minus audio-only (95% session-bootstrap CI)", "",
        "A negative far_per_h difference indicates fewer flagged normal windows. Compare test recall alongside it.", "",
        _md(main), "",
        "## All models, true alignment", "", _md(clean[cols]), "",
        "## Figures", "",
        "![False alarms by transitions](far_by_transitions.png)", "",
        "False alarms per hour on normal test windows, split by command transitions per window.", "",
        "![AUC vs command shift](auc_vs_shift.png)", "",
        "Soft-fault AUC when the commands are shifted relative to the audio. Dashed lines are audio-only models.", "",
        "![Alignment curve](alignment_consistency_curve.png)", "",
        "How well audio predicts the commands at each shift. The minimum should sit at 0 s.", "",
        "## Pipeline checks", "", _md(pd.DataFrame(checks)) if checks else "No check logs found.", "",
        "Full tables: `metrics.csv`, `comparisons.csv`, `verdicts.csv`.",
    ]
    (paths.results / "REPORT.md").write_text("\n".join(txt), encoding="utf-8")
    print(f"report written to {paths.results / 'REPORT.md'}")
