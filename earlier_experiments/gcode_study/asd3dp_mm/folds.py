"""Session-disjoint folds for the multimodal stage.

Normal sessions are grouped by their G-code file (same file = same commanded
motion). Inside each group, sessions rotate through train / validation / test
across folds, so every fold tests on normal sessions whose commands were seen in
training. A group with fewer than three sessions stays in training. Fault
sessions rotate through validation (threshold choice) and test, per fault family.
No session is ever in two roles within a fold.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def make_folds(win: pd.DataFrame, n_folds: int) -> pd.DataFrame:
    ses = win.groupby("session").agg(fault_mode=("fault_mode", "first"),
                                     gcode_group=("gcode_group", "first")).reset_index()
    rows = []
    for f in range(n_folds):
        for (grp), d in ses[ses.fault_mode == "none"].groupby("gcode_group"):
            names = sorted(d.session)
            for i, s in enumerate(names):
                if len(names) < 3:
                    role = "train"
                else:
                    k = i % n_folds
                    role = "test" if k == f else ("val" if k == (f + 1) % n_folds else "train")
                rows.append((f, s, role))
        for fam, d in ses[ses.fault_mode != "none"].groupby("fault_mode"):
            names = sorted(d.session)
            for i, s in enumerate(names):
                role = "test" if i % n_folds == f else "val"
                if len(names) == 1:
                    role = "test"
                rows.append((f, s, role))
    folds = pd.DataFrame(rows, columns=["fold", "session", "role"])
    for f, d in folds.groupby("fold"):
        assert d.session.is_unique, f"session in two roles in fold {f}"
    return folds


def describe(folds: pd.DataFrame, win: pd.DataFrame) -> pd.DataFrame:
    meta = win.groupby("session").agg(fault_mode=("fault_mode", "first"),
                                      gcode_group=("gcode_group", "first"))
    d = folds.join(meta, on="session")
    return d.groupby(["fold", "role", "fault_mode"]).session.apply(lambda s: " ".join(x[-5:] for x in s)).unstack("role")
