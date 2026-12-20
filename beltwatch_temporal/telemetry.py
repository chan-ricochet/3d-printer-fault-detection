"""Reconstruct the archived per-clip transition counts from synchronized printer logs."""
import numpy as np
import pandas as pd

TIME = "release_time_seconds"
STATE = ["gcode_move_speed", "toolhead_x", "toolhead_y", "extruder_velocity"]


def event_count(raw, starts):
    # Sparse status messages update only the fields that changed.
    if raw.empty:
        return np.full(len(starts), np.nan)
    raw = raw.copy()
    raw.columns = raw.columns.str.strip().str.lower().str.lstrip('\ufeff')
    t = raw.reindex(columns=[TIME]+STATE).apply(pd.to_numeric,errors='coerce')
    t = t.replace([np.inf,-np.inf],np.nan).dropna(subset=[TIME]).sort_values(TIME,kind='stable')
    stamps = t[TIME].to_numpy(dtype=float)
    times = starts[:, None] + np.arange(200)/20
    values = np.full((*times.shape,4),np.nan)
    if len(stamps):
        ix = stamps.searchsorted(times, side='right') - 1
        covered = (ix >= 0) & (times <= stamps[-1])
        values[covered] = t[STATE].ffill().to_numpy(dtype=float)[ix[covered]]
    speed,x,y,e = values.transpose(2,0,1)
    valid = np.isfinite(values).mean(axis=1)
    good_speed = valid[:,0] >= .9
    good_motion = valid[:,1:3].min(1) >= .9
    good_e = valid[:,3] >= .9

    def reversals(row):
        # Ignore stationary updates, count each change of direction once.
        moving = row[np.abs(row) > .05]
        return np.sum(moving[1:]*moving[:-1] < 0)

    dx,dy = np.diff(x),np.diff(y)
    changes = np.abs(np.diff(speed)) >= np.maximum(300., .2*np.abs(speed[:,:-1]))
    on = e > .05
    switches = (on[:,1:] != on[:,:-1]) & np.isfinite(e[:,1:]) & np.isfinite(e[:,:-1])
    events = (changes.sum(1) + switches.sum(1) + np.array([reversals(row) for row in dx])
              + np.array([reversals(row) for row in dy]))
    return np.where(good_speed & good_motion & good_e, events, np.nan)


def recompute(df, root):
    folders = list((root / "data").rglob("telemetry_sync/by_session"))
    if len(folders) != 1:
        raise ValueError("Expected one telemetry_sync/by_session folder below data/")
    audit = pd.read_csv(root / "multifault" / "audit.csv").set_index("clip_uid").loc[df.index]
    if not audit.release_session_id.equals(df.release_session_id):
        raise ValueError("Manifest session mismatch")
    values = pd.Series(index=df.index, dtype=float)
    for sid, group in audit.groupby("release_session_id"):
        try:
            raw = pd.read_csv(folders[0] / (sid + ".csv"), low_memory=False)
        except (FileNotFoundError, pd.errors.EmptyDataError):
            raw = pd.DataFrame()
        values.loc[group.index] = event_count(raw, group.clip_start_seconds.to_numpy(float))
    if values.isna().all():
        raise ValueError("No complete windows. Check the synchronized telemetry files.")
    print("Event counts differing from the archived data:", (~np.isclose(values, df.events, equal_nan=True)).sum())
    return values
