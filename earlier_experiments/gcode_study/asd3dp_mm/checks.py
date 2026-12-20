"""Pipeline checks: data integrity, reproduction gate, audio-command alignment."""
from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd

from . import gcode as G
from .config import CheckLog, Paths
from .schema import load_resolved

SPLIT_DIR = "runs/splits/dcase2026_seed13711"
EXPECTED_SPLIT_HASHES = {  # from the repository's tests/test_runs_artifact.py
    "run20_train.csv": "f765a1c63c020f60bc9fdd229078b84745ca1c1ba9ac8ea1dd7b249f15834f5a",
    "run20_test.csv": "c0b95db860ace22dc7f2633e30ced5d1aab9d05b7a835fb7a594b97c997d533d",
}
PUBLISHED_AE = {  # runs/dcase_baseline_ae/results/run20_*: per seed, then per fault family mean
    "seed_auc": {23711: 0.8166777777777777, 23712: 0.7795666666666667, 23713: 0.7906444444444445},
    "fault_auc_mean": {"belt_tension_abnormal": 0.7230888888888889,
                       "extruder_cogging_or_no_extrusion": 0.6654111111111111,
                       "toolhead_collision": 0.9983888888888889},
}


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def auc(neg, pos) -> float:
    from scipy.stats import rankdata
    r = rankdata(np.r_[neg, pos])
    return float((r[len(neg):].sum() - len(pos) * (len(pos) + 1) / 2) / (len(neg) * len(pos)))


# ----------------------------------------------------------------------------- stage 1
def check_data(cfg: dict, paths: Paths) -> bool:
    log = CheckLog(paths, "01_data")
    ann = paths.ann
    log.add("release root exists", paths.release.is_dir(), str(paths.release))
    log.add("annotations folder exists", ann.is_dir(), str(ann))
    manifest = paths.repo / "metadata" / "annotation_bundle_manifest.csv"
    if manifest.is_file() and ann.is_dir():
        m = pd.read_csv(manifest)
        m = m[~m.path.str.endswith(".DS_Store")]
        missing, bad = [], []
        for _, r in m.iterrows():
            f = paths.release / r.path
            if not f.is_file():
                missing.append(r.path)
            elif f.stat().st_size != r.bytes or sha256(f) != r.sha256:
                bad.append(r.path)
        log.add("annotation files present", not missing, f"{len(m) - len(missing)}/{len(m)} present"
                + (f"; first missing: {missing[0]}" if missing else ""))
        log.add("annotation hashes match published manifest", not bad,
                f"{len(bad)} mismatched" + (f"; first: {bad[0]}" if bad else ""))
    else:
        log.add("annotation hash check", None, f"skipped: {manifest} not found (clone the repo first)")

    split = paths.repo / SPLIT_DIR
    if split.is_dir():
        for name, h in EXPECTED_SPLIT_HASHES.items():
            log.add(f"split {name} hash", sha256(split / name) == h)
        tr, te = pd.read_csv(split / "run20_train.csv"), pd.read_csv(split / "run20_test.csv")
        log.add("train/test sessions disjoint", not set(tr.release_session_id) & set(te.release_session_id))
        log.add("split sizes 1000/600", (len(tr), len(te)) == (1000, 600), f"{len(tr)}/{len(te)}")
        miss = [p for p in pd.concat([tr, te]).clip_audio_file if not (paths.release / p).is_file()]
        log.add("all 1,600 split clip files exist in this release", not miss,
                f"{len(miss)} missing" + (f"; first: {miss[0]}" if miss else ""))
    else:
        log.add("split manifests", False, f"{split} not found")

    em = ann / "clip" / "event_clean_manifest.csv"
    if em.is_file():
        import soundfile as sf
        c = pd.read_csv(em, low_memory=False)
        ch = c[c.channel == cfg["audio"]["channel"]]
        log.add("event-clean clips for the channel", len(ch) == 9067, f"{len(ch)} rows (expected 9,067)")
        log.add("sessions", ch.release_session_id.nunique() == 41, f"{ch.release_session_id.nunique()} (expected 41)")
        bad_sr, bad_len, miss = 0, 0, 0
        for p in ch.clip_audio_file:
            f = paths.release / p
            if not f.is_file():
                miss += 1; continue
            info = sf.info(f)
            bad_sr += info.samplerate != 48000
            bad_len += abs(info.frames / info.samplerate - 10.0) > 0.01
        log.add("clip files exist", miss == 0, f"{miss} missing")
        log.add("clips are 48 kHz", bad_sr == 0, f"{bad_sr} not 48 kHz")
        log.add("clips are 10.00 s", bad_len == 0, f"{bad_len} not 10 s")
        gdir = ann / "session" / "audio_gcode_sync_full" / "by_session"
        nog = [s for s in ch.release_session_id.unique() if not (gdir / f"{s}.csv").is_file()]
        log.add("timed G-code for every session", not nog, f"{len(nog)} missing")
    else:
        log.add("event_clean_manifest.csv", False, f"{em} not found")
    log.write()
    return not log.failed


# ----------------------------------------------------------------------------- stage 2
def check_reproduction(cfg: dict, paths: Paths, outputs=None) -> bool:
    log = CheckLog(paths, "02_reproduction")
    g = cfg["gates"]
    outputs = outputs or paths.repo / "runs/dcase_baseline_ae/public_reproduction/work/outputs"
    te = pd.read_csv(paths.repo / SPLIT_DIR / "run20_test.csv")
    fault = dict(zip(te.clip_uid, te.fault_mode))
    seeds, fam_auc = {}, {}
    for seed in (23711, 23712, 23713):
        f = outputs / f"seed_{seed}" / "file_scores.csv"
        if not f.is_file():
            log.add(f"seed {seed} scores", False, f"{f} not found"); continue
        d = pd.read_csv(f)
        d["clip_uid"] = d.basename.str.extract(r"(asd3dp_s\d+_clip\d+)")[0]
        d["fault"] = d.clip_uid.map(fault)
        log.add(f"seed {seed}: 600 scored files mapped to the split", len(d) == 600 and d.fault.notna().all())
        n = d[d.label == 0].score.values
        seeds[seed] = auc(n, d[d.label == 1].score.values)
        log.add(f"seed {seed} AUC", None, f"{seeds[seed]:.4f} (published {PUBLISHED_AE['seed_auc'][seed]:.4f})")
        for fam, dd in d[d.label == 1].groupby("fault"):
            fam_auc.setdefault(fam, []).append(auc(n, dd.score.values))
    if seeds:
        mean = float(np.mean(list(seeds.values())))
        lo, hi = g["repro_mean_auc"]
        log.add("mean AUC within gate", lo <= mean <= hi, f"{mean:.4f} in [{lo}, {hi}]")
        for fam, vals in fam_auc.items():
            m = float(np.mean(vals))
            pub = PUBLISHED_AE["fault_auc_mean"][fam]
            if fam == "toolhead_collision":
                log.add("collision AUC near 1", m >= g["repro_collision_auc_min"], f"{m:.4f}")
            else:
                log.add(f"{fam} AUC near published", abs(m - pub) <= g["repro_fault_auc_tolerance"],
                        f"{m:.4f} vs {pub:.4f}")
        soft = [np.mean(v) for k, v in fam_auc.items() if k != "toolhead_collision"]
        coll = np.mean(fam_auc.get("toolhead_collision", [np.nan]))
        log.add("pattern: soft faults harder than collision", bool(soft) and max(soft) < coll)
    log.write()
    return not log.failed


# ----------------------------------------------------------------------------- stage 4
def check_alignment(cfg: dict, paths: Paths, max_clips_per_session: int = 30) -> bool:
    log = CheckLog(paths, "04_alignment")
    fdir = paths.features
    win = pd.read_csv(fdir / "windows.csv")
    ctx = np.load(fdir / "context.npy")[0]
    meta = json.loads((fdir / "context_meta.json").read_text())
    feats = meta["features"]
    F = pd.DataFrame(ctx, columns=feats)
    envs = np.load(fdir / "envelopes.npz")
    resolved = load_resolved(paths)
    col = resolved["columns"]
    gdir = paths.ann / "session" / "audio_gcode_sync_full" / "by_session"
    hop = cfg["audio"]["envelope_hop_s"]

    # 4.1 command sanity
    log.add("context has no NaN/inf", bool(np.isfinite(ctx).all()))
    fr = [c for c in feats if c.startswith("frac_")]
    log.add("fractions within [0, 1]", bool(((F[fr] >= -1e-6) & (F[fr] <= 1.05)).all().all()))
    log.add("feed rates plausible (<= 1000 mm/s)", bool((F.feed_max <= 1000).all()), f"max {F.feed_max.max():.1f}")
    idle = F.frac_idle.values > 0.99
    by_ses = pd.Series(idle).groupby(win.session).mean()
    worst = by_ses.sort_values(ascending=False)
    log.add("windows inside printing/motion clips are not idle", bool((by_ses < 0.5).all()),
            f"max idle share {worst.iloc[0]:.2f} in {worst.index[0]}; a high share means the time column or offset is wrong")

    # 4.2 lag between loudness and commanded speed
    lags = np.round(np.arange(-2.0, 2.0001, hop), 3)
    rng = np.random.default_rng(0)
    clips = win.groupby("clip_uid").agg(session=("session", "first"), t0=("t0", "min"))
    rows = []
    for ses, d in clips.groupby("session"):
        moves = G.load_session_moves(gdir / f"{ses}.csv", col["gcode_time"], col["gcode_line"])
        pick = d.sample(min(len(d), max_clips_per_session), random_state=0)
        a_all, s_by_lag = [], {L: [] for L in lags}
        for uid, r in pick.iterrows():
            env = np.log(envs[uid] + 1e-8)
            t = r.t0 + hop / 2 + hop * np.arange(len(env))
            if env.std() == 0:
                continue
            a_all.append((env - env.mean()) / env.std())
            for L in lags:
                s_by_lag[L].append(G.speed_series(moves, t - L))
        if not a_all:
            continue
        a = np.concatenate(a_all)
        corr = []
        for L in lags:
            s = np.concatenate(s_by_lag[L])
            corr.append(np.corrcoef(a, s)[0, 1] if s.std() > 0 else np.nan)
        corr = np.asarray(corr)
        if np.all(~np.isfinite(corr)):
            rows.append({"session": ses, "best_lag_s": np.nan, "corr_at_best": np.nan, "corr_at_0": np.nan}); continue
        b = int(np.nanargmax(np.abs(corr)))
        rows.append({"session": ses, "best_lag_s": float(lags[b]), "corr_at_best": float(corr[b]),
                     "corr_at_0": float(corr[np.argmin(np.abs(lags))])})
    lag = pd.DataFrame(rows)
    lag.to_csv(paths.checks / "lag_per_session.csv", index=False)
    usable = lag[lag.corr_at_best.abs() >= 0.1]
    if len(usable):
        med = float(usable.best_lag_s.median())
        out = usable[usable.best_lag_s.abs() > 2 * cfg["gates"]["max_abs_session_lag_s"]].session.tolist()
        log.add("median loudness-vs-speed lag near 0", abs(med) <= cfg["gates"]["max_abs_session_lag_s"],
                f"{med:+.2f} s over {len(usable)} sessions with |corr| >= 0.1 (positive: audio lags commands)")
        log.add("no session far off", None if out else True, "outliers: " + (", ".join(out) if out else "none"))
    else:
        log.add("loudness-vs-speed lag", None, "no session with |corr| >= 0.1; speed varies too little to estimate lag")

    # 4.3 retraction signature (paper: retraction quieter and brighter than deposition)
    n = win.label == "normal"
    ret = n & (F.frac_retract >= 0.1)
    dep = n & (F.frac_extrude >= 0.8) & (F.frac_retract == 0)
    res = []
    for ses in win[ret].session.unique():
        r_, d_ = win[ret & (win.session == ses)], win[dep & (win.session == ses)]
        if len(r_) >= 5 and len(d_) >= 5:
            res.append({"session": ses, "rms_lower": np.median(r_.rms) < np.median(d_.rms),
                        "centroid_higher": np.median(r_.centroid) > np.median(d_.centroid)})
    res = pd.DataFrame(res)
    if len(res):
        log.add("retraction windows quieter than deposition", None if res.rms_lower.mean() < 0.5 else True,
                f"{res.rms_lower.mean():.0%} of {len(res)} sessions")
        log.add("retraction windows brighter than deposition", None if res.centroid_higher.mean() < 0.5 else True,
                f"{res.centroid_higher.mean():.0%} of {len(res)} sessions")
    else:
        log.add("retraction signature", None, "too few retraction windows")

    # 4.4 optional: G-code speed vs telemetry speed
    if col.get("telemetry_speed") and col.get("telemetry_time"):
        tdir = paths.ann / "session" / "telemetry_sync" / "by_session"
        cs = []
        for ses, d in win.groupby("session"):
            tf = tdir / f"{ses}.csv"
            if not tf.is_file():
                continue
            t = pd.read_csv(tf, usecols=[col["telemetry_time"], col["telemetry_speed"]]).dropna()
            tt = t[col["telemetry_time"]].to_numpy(float)
            sp = t[col["telemetry_speed"]].to_numpy(float)
            if len(tt) == 0:
                continue
            o = np.argsort(tt); tt, sp = tt[o], sp[o]
            mids = d.t0.values + cfg["audio"]["window_s"] / 2
            tel = np.interp(mids, tt, sp)
            g = F.loc[d.index, "feed_mean"].values
            if tel.std() > 0 and g.std() > 0:
                cs.append(np.corrcoef(tel, g)[0, 1])
        if cs:
            log.add("G-code speed agrees with telemetry speed", None if np.median(cs) < 0.3 else True,
                    f"median per-session corr {np.median(cs):.2f}")

    # 4.5 do matched-G-code fault sessions have the same commands as normal ones?
    rows = []
    for fam, d in win[win.label == "anomaly"].groupby("fault_mode"):
        grp = set(d.gcode_group)
        nm = win[(win.label == "normal") & win.gcode_group.isin(grp)]
        if len(nm) == 0:
            rows.append({"fault_mode": fam, "matched_normal_windows": 0}); continue
        smd = (F.loc[d.index].mean() - F.loc[nm.index].mean()) / (F.loc[nm.index].std() + 1e-6)
        top = smd.abs().sort_values(ascending=False).head(3)
        rows.append({"fault_mode": fam, "matched_normal_windows": len(nm),
                     "largest_std_mean_diffs": "; ".join(f"{k} {smd[k]:+.2f}" for k in top.index)})
    pd.DataFrame(rows).to_csv(paths.checks / "command_differences_fault_vs_matched_normal.csv", index=False)
    for r in rows:
        log.add(f"matched normal sessions exist for {r['fault_mode']}", r["matched_normal_windows"] > 0 or None,
                r.get("largest_std_mean_diffs", "no normal session shares this G-code (protocol-specific commands)"))

    example_figure(cfg, paths, win, F)
    log.write()
    return not log.failed


def example_figure(cfg, paths, win, F, n=3) -> None:
    """Spectrogram of whole clips with commanded speed and extrusion drawn on the same time axis."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    logmel = np.load(paths.features / "logmel.npy", mmap_mode="r")
    uids = win[win.label == "normal"].drop_duplicates("session").clip_uid.head(n).tolist()
    # Shows: example clips: spectrogram (time across, mel band up) with commanded feed and extrusion share per 1 s window.
    # Methods:
    # 1. Concatenate the 1 s log-mel patches of one normal 10 s clip per session.
    # 2. Overlay the G-code context of each window: mean commanded feed (white) and share of time extruding (cyan).
    fig, axes = plt.subplots(len(uids), 1, figsize=(10, 2.6 * len(uids)), squeeze=False)
    for ax, uid in zip(axes[:, 0], uids):
        d = win[win.clip_uid == uid].sort_values("j")
        spec = np.concatenate([np.asarray(logmel[i], dtype=np.float32) for i in d.win], axis=1)
        T = len(d) * cfg["audio"]["window_s"]
        ax.imshow(spec, aspect="auto", origin="lower", extent=[0, T, 0, spec.shape[0]], cmap="magma")
        x = d.j.values * cfg["audio"]["window_s"]
        ax2 = ax.twinx()
        ax2.step(x, F.loc[d.index, "feed_mean"], where="post", color="white", lw=1.5, label="feed mm/s")
        ax2.step(x, F.loc[d.index, "frac_extrude"] * F.feed_mean.max(), where="post", color="cyan",
                 lw=1, label="extruding (scaled)")
        ax.set_title(f"{uid}", fontsize=9); ax.set_ylabel("mel band"); ax2.set_ylabel("feed (mm/s)")
    axes[-1, 0].set_xlabel("time in clip (s)")
    axes[0, 0].figure.legend(*ax2.get_legend_handles_labels(), loc="upper right", fontsize=8)
    fig.tight_layout(); fig.savefig(paths.checks / "alignment_examples.png", dpi=120); plt.close(fig)
