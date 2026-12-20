"""Train every scorer on each fold and score validation and test windows under each condition.

Conditions change only the context given to validation and test windows (training
context is never altered), and the threshold is re-chosen on the altered
validation set so every condition is compared at the same recall:
  clean            true alignment
  shuffle_global   context rows permuted across all windows
  shuffle_session  context rows permuted within each session (keeps the session's
                   command distribution, destroys moment-to-moment timing)
  shift_<s>        context computed with the command timeline moved by s seconds
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

from . import models as M
from .config import Paths
from .folds import describe, make_folds

AUDIO_ONLY = ["A_knn", "A_ae"]
CONTEXT_MODELS = ["P", "LF", "B", "C", "D", "DA"]


def load_features(paths: Paths):
    f = paths.features
    win = pd.read_csv(f / "windows.csv")
    logmel = np.load(f / "logmel.npy", mmap_mode="r")
    ctx = np.load(f / "context.npy")
    meta = json.loads((f / "context_meta.json").read_text())
    return win, logmel, ctx, meta


def conditions(shifts: list[float]) -> list[tuple[str, int | None]]:
    conds = [("clean", 0), ("shuffle_global", None), ("shuffle_session", None)]
    conds += [(f"shift_{s:+g}", i) for i, s in enumerate(shifts) if i > 0]
    return conds


def corrupt(ctx_all: np.ndarray, idx: np.ndarray, cond: str, shift_index: int | None,
            sessions: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    if shift_index is not None:
        return ctx_all[shift_index, idx]
    base = ctx_all[0, idx]
    if cond == "shuffle_global":
        return base[rng.permutation(len(idx))]
    if cond == "shuffle_session":
        out = base.copy()
        for s in np.unique(sessions):
            pos = np.where(sessions == s)[0]
            out[pos] = base[pos[rng.permutation(len(pos))]]
        return out
    raise ValueError(cond)


def threshold_at_recall(scores: np.ndarray, is_target: np.ndarray, recall: float) -> float:
    s = np.sort(scores[is_target])[::-1]
    if len(s) == 0:
        return float("inf")
    return float(s[max(int(np.ceil(recall * len(s))) - 1, 0)])


def run(cfg: dict, paths: Paths, device: str = "cpu", folds_only: bool = False) -> None:
    mc, ec, fc = cfg["models"], cfg["evaluation"], cfg["folds"]
    win, logmel, ctx_all, meta = load_features(paths)
    folds = make_folds(win, fc["n_folds"])
    folds.to_csv(paths.results / "folds.csv", index=False)
    print(describe(folds, win).to_string())
    if folds_only:
        return
    conds = conditions(meta["shifts_s"])
    results: dict[str, list] = {}
    histories = {}
    diag: list[dict] = []
    for f in range(fc["n_folds"]):
        t_start = time.time()
        role = folds[folds.fold == f].set_index("session").role
        r = win.session.map(role)
        rng = np.random.default_rng(fc["seed"] + f)
        tr = np.where((r == "train") & (win.label == "normal"))[0]
        if len(tr) > fc["max_train_windows"]:
            tr = np.sort(rng.choice(tr, fc["max_train_windows"], replace=False))
        va = np.where((r == "val") & (win.label != "excluded"))[0]
        te = np.where((r == "test") & (win.label != "excluded"))[0]
        print(f"fold {f}: train {len(tr)} val {len(va)} test {len(te)} windows")
        lm_tr = np.asarray(logmel[tr]); lm_va = np.asarray(logmel[va]); lm_te = np.asarray(logmel[te])

        emb = M.AudioEmbedder(mc["pca_dim"]).fit(lm_tr)
        e_tr, e_va, e_te = emb.transform(lm_tr), emb.transform(lm_va), emb.transform(lm_te)
        s_tr, s_va, s_te = emb.standardized(lm_tr), emb.standardized(lm_va), emb.standardized(lm_te)
        cstd = M.Standardizer().fit(ctx_all[0, tr])
        c_tr = cstd(ctx_all[0, tr])

        va_normal = (win.label.values[va] == "normal")
        va_target = (win.label.values[va] == "anomaly") & np.isin(win.fault_mode.values[va], ec["recall_families"])
        if not va_target.any() or not va_normal.any() or not len(tr) or not len(te):
            raise ValueError(f"Fold {f} is missing required windows. Check labels, timestamps and G-code groups.")

        # Audio-only scorers: train and score once, context-free.
        film_dummy = M.FiLMScorer(c_tr.shape[1], False, mc["ae_epochs"], mc["ae_batch_windows"],
                                  mc["ae_lr"], device, mc["seed"]).fit(lm_tr, c_tr)
        film_ctx = M.FiLMScorer(c_tr.shape[1], True, mc["ae_epochs"], mc["ae_batch_windows"],
                                mc["ae_lr"], device, mc["seed"]).fit(lm_tr, c_tr)
        cons = M.ConsistencyScorer(s_tr.shape[1], c_tr.shape[1], mc["d_epochs"], mc["d_lr"],
                                   device, mc["seed"]).fit(s_tr, c_tr)
        histories[f] = {"A_ae": film_dummy.history, "C": film_ctx.history, "D": cons.history}

        base = {
            "A_knn": (M.knn_score(e_tr, e_va, mc["knn_k"], device), M.knn_score(e_tr, e_te, mc["knn_k"], device)),
            "A_ae": (film_dummy.score(lm_va, np.zeros((len(va), c_tr.shape[1]))),
                     film_dummy.score(lm_te, np.zeros((len(te), c_tr.shape[1])))),
        }

        def zstats(v):
            mu, sd = v[va_normal].mean(), v[va_normal].std() + 1e-9
            return mu, sd

        def record(name, cond, sv, st):
            thr = threshold_at_recall(sv, va_target, ec["recall_target"])
            mu, sd = zstats(sv)
            results.setdefault(f"{name}|{cond}", []).append(pd.DataFrame({
                "fold": f, "win": te, "score": st, "z": (st - mu) / sd, "decision": st >= thr,
                "threshold": thr}))

        for name, (sv, st) in base.items():
            record(name, "clean", sv, st)

        # Alignment diagnostic: how well the audio predicts the commands at each shift,
        # always measured with the residual scale of the true alignment.
        cons.calibrate(s_va[va_normal], cstd(ctx_all[0, va])[va_normal])
        sd_clean = cons.res_sd.copy()
        te_normal = win.label.values[te] == "normal"
        for cond, si in conds:
            cva = cstd(corrupt(ctx_all, va, cond, si, win.session.values[va], rng))
            cte = cstd(corrupt(ctx_all, te, cond, si, win.session.values[te], rng))
            sc = {}
            sc["P"] = (M.knn_score(c_tr, cva, mc["knn_k"], device), M.knn_score(c_tr, cte, mc["knn_k"], device))
            sc["B"] = (M.gated_knn_score(e_tr, c_tr, e_va, cva, mc["knn_k"], mc["gate_m"], device),
                       M.gated_knn_score(e_tr, c_tr, e_te, cte, mc["knn_k"], mc["gate_m"], device))
            sc["C"] = (film_ctx.score(lm_va, cva), film_ctx.score(lm_te, cte))
            raw = cons.residuals(s_te[te_normal], cte[te_normal]) / sd_clean
            diag.append({"fold": f, "condition": cond,
                         "d_error_normal_test": float((raw ** 2).mean()),
                         "per_feature": dict(zip(meta["features"], (raw ** 2).mean(0).round(4).tolist()))})
            cons.calibrate(s_va[va_normal], cva[va_normal])
            sc["D"] = (cons.score(s_va, cva), cons.score(s_te, cte))

            def zsum(x, y):
                (mx, sx), (my, sy) = zstats(x[0]), zstats(y[0])
                return ((x[0] - mx) / sx + (y[0] - my) / sy, (x[1] - mx) / sx + (y[1] - my) / sy)

            sc["LF"] = zsum(base["A_knn"], sc["P"])
            sc["DA"] = zsum(base["A_knn"], sc["D"])
            for name in CONTEXT_MODELS:
                record(name, cond, *sc[name])
        print(f"fold {f} done in {time.time() - t_start:.0f} s")

    out = {}
    for key, parts in results.items():
        df = pd.concat(parts, ignore_index=True)
        for col in ("fold", "win", "score", "z", "decision", "threshold"):
            out[f"{key}|{col}"] = df[col].to_numpy()
    np.savez_compressed(paths.results / "test_scores.npz", **out)
    (paths.results / "training_history.json").write_text(json.dumps(histories, indent=1))
    (paths.results / "consistency_vs_shift.json").write_text(json.dumps(diag, indent=1))
    print(f"scores written to {paths.results / 'test_scores.npz'}")
