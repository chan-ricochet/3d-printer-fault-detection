"""Run with: python -m pytest -q tests   (about 1-2 minutes on CPU)."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from asd3dp_mm import gcode as G  # noqa: E402


def test_gcode_parser_basic():
    lines = ["G90", "M83", "G1 X10 Y0 E0.5 F6000", "G1 E-0.8 F2400", "G1 X10 Y10 F3000", "G1 X0 Y10 E0.3"]
    t = np.array([0.0, 0.0, 0.0, 0.1, 0.2, 0.5])
    m = G.parse_moves(t, lines)
    assert list(m.kind) == [G.TYPE_EXTRUDE, G.TYPE_RETRACT, G.TYPE_TRAVEL, G.TYPE_EXTRUDE]
    assert np.allclose(m.feed, [100, 40, 50, 50])
    f = G.window_features(m, 0.0, 1.0)
    assert 0 <= f["frac_idle"] <= 1 and f["reversals"] >= 1 and f["extrusion_changes"] >= 1


def test_relative_and_absolute_extrusion():
    m_abs = G.parse_moves(np.array([0, 0, 1, 2]), ["M82", "G1 X10 E1 F600", "G1 X20 E2", "G1 X30 E1.5"])
    assert list(m_abs.kind) == [G.TYPE_EXTRUDE, G.TYPE_EXTRUDE, G.TYPE_TRAVEL]


def test_shifted_context_differs():
    m = G.parse_moves(np.arange(6.0), ["M83", "G1 X10 F600", "G1 X20 F6000", "G1 X0 F600", "G1 X50 F6000", "G1 X0 F600"])
    a = G.windows_frame(m, np.array([1.0, 2.0]), 1.0, 0.0)
    b = G.windows_frame(m, np.array([1.0, 2.0]), 1.0, 1.0)
    assert not np.allclose(a.feed_mean, b.feed_mean)


def test_end_to_end_synthetic(tmp_path):
    rel, work = tmp_path / "release", tmp_path / "work"
    env = {**os.environ, "RELEASE_ROOT": str(rel), "WORK_ROOT": str(work), "REPO_ROOT": str(tmp_path / "none"),
           "PYTHONUTF8": "1", "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"}
    cfg = tmp_path / "cfg.yaml"
    txt = (ROOT / "configs/default.yaml").read_text()
    txt = txt.replace("ae_epochs: 20", "ae_epochs: 2").replace("d_epochs: 30", "d_epochs: 5")
    txt = txt.replace("bootstrap_reps: 500", "bootstrap_reps: 20")
    cfg.write_text(txt)
    run = lambda *a: subprocess.run([sys.executable, *a], cwd=ROOT, env=env, check=True,
                                    capture_output=True, text=True)
    run("tests/make_synthetic.py", "--out", str(rel), "--clips", "6")
    for stage in ("schema", "features", "align", "run", "report"):
        run("-m", "asd3dp_mm", stage, "--config", str(cfg), "--device", "cpu")
    assert json.loads((work / "checks/04_alignment.json").read_text())["failed"] is False
    v = pd.read_csv(work / "results/verdicts.csv")
    assert set(v.model) == {"B", "C", "D", "DA", "LF"}
    m = pd.read_csv(work / "results/metrics.csv")
    clean = m[m.condition == "clean"].set_index("model")
    # recall is matched by construction on validation; test recall should be in the same region
    assert clean.soft_recall.between(0.6, 1.0).all()
    assert (work / "results/REPORT.md").is_file()
