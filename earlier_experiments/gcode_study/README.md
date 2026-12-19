# ASD3DP: reproduce the audio baseline, then test audio + commands

This package does two things with the [ASD3DP](https://github.com/LUDO-Lab-Research/ASD3DP) dataset
(one Voron 0.2 printer, 4 microphones, 41 sessions, 9,067 ten-second clips):

1. **Reproduces** the paper's audio-only autoencoder baseline with the repository's own code,
   and checks the result against the published numbers.
2. **Tests whether adding the printer's commands (G-code) to the audio detects faults better
   than audio alone.** It does this at the same fault recall, for each fault type, with controls
   that show *why* any gain happens.

Every stage writes pass/fail checks to `work/checks/`, and later stages refuse to start if an
earlier gate failed (override with `--force`).

---

## The question, and how the code answers it

The paper used audio only on purpose: process data was joined to detector outputs only after the
models and thresholds were fixed (Sections 1 and 5.1). A commands-only baseline was listed as future
work (Section 6). Some faults are induced *through* G-code, so **a commands-only model can score
well by recognising the fault protocol rather than hearing the fault.** The code reports that
honestly and keeps it separate from the main question.

For each fault family, comparing against normal sessions that ran **the same G-code file**
where one exists, the code reports four comparisons:

| # | Comparison | What it tells you |
|---|---|---|
| 1 | Multimodal vs audio-only | **The main question.** Change in AUC, and change in false alarms per hour at the same 90% recall |
| 2 | Multimodal vs commands-only | Does the audio add anything beyond the commands? |
| 3 | Conditioning vs adding scores | Does a model that *uses* the commands beat simply adding an audio score and a commands score? |
| 4 | True timing vs within-session shuffle | Is the gain from matching each sound to *its* command, or from a session-level fingerprint? |

Confidence intervals come from resampling **whole sessions**, never individual clips.
A fault family is flagged `protocol_detectable` when the commands-only model alone separates
it from normal (AUC > 0.60).

### Models (all trained on normal sound only)

| Name | Type | How it scores a 1 s window |
|---|---|---|
| `A_knn` | audio only | Distance to the 5 most similar normal windows (pooled log-mel embedding) |
| `A_ae` | audio only | Reconstruction error of an autoencoder given a dummy context (same size as `C`) |
| `P` | **commands only** | Distance to the 5 most similar normal command vectors |
| `LF` | audio + commands | `A_knn` score plus `P` score, each standardised |
| `B` | audio + commands | Audio distance, but only among normal windows with similar commands |
| `C` | audio + commands | Autoencoder whose layers are scaled and shifted by the commands (FiLM) |
| `D` | audio + commands | Predict the commands from the sound; a mismatch raises the score |
| `DA` | audio + commands | `D` score plus `A_knn` score |

`B` is compared with `A_knn`, and `C` with `A_ae` (same network, dummy vs real context). `LF`, `D`
and `DA` are compared with `A_knn`.

### What "context" contains

17 features per 1 s window, all from the **commanded** motion in the timed G-code:
- share of time extruding, travelling, retracting and idle;
- mean, max and largest change in feed rate, plus an estimated speed;
- share of time moving in each X/Y direction;
- direction reversals, extrusion on/off changes, speed changes, number of moves, Z moves.

Temperatures, print progress, elapsed time and file position are left out on purpose, because
they mostly identify the session. Edit `context.features` in `configs/default.yaml` to change this.

---

## How the code checks that audio and commands line up

| Stage | Check | Pass rule |
|---|---|---|
| 1 data | Annotation files match the repo's published SHA-256 manifest | all match |
| 1 data | Split CSVs match their published hashes; train/test sessions disjoint; all 1,600 split clips exist | all true |
| 1 data | Every clip is 48 kHz and exactly 10 s; timed G-code exists for every session | all true |
| 2 reproduction | Mean AUC over 3 seeds | 0.77–0.82 (paper 0.796) |
| 2 reproduction | Collision near 1; belt and extruder within 0.08 of published; soft faults harder than collision | all true |
| 4 alignment | Context finite, fractions in [0, 1], feed ≤ 1000 mm/s | all true |
| 4 alignment | Windows inside printing clips are not "idle" (catches a wrong time column) | < 50% idle in every session |
| 4 alignment | **Lag check:** cross-correlate loudness with commanded speed at −2…+2 s | median best lag within ±0.3 s |
| 4 alignment | **Retraction signature:** retraction windows quieter and brighter than deposition (paper Section 5.3) | warning only |
| 4 alignment | G-code speed vs telemetry speed (if a telemetry speed column is found) | warning only |
| 4 alignment | Command differences between fault and matched-normal sessions | reported |
| run | **Shift test:** commands moved by ±0.25, 0.5, 1, 2 s; a real benefit should be largest at 0 | see `auc_vs_shift.png` |
| run | **Consistency curve:** how well audio predicts commands at each shift; the minimum should sit at 0 s | see `alignment_consistency_curve.png` |
| run | Shuffled context (global and within session); thresholds re-chosen so recall stays matched | in comparisons 4 / 4b |

The pipeline was tested end to end on a synthetic dataset (`tests/make_synthetic.py`). There, the
sound is generated from the commands, and one fault is "extrusion sound missing while extrusion is
commanded". The lag check found an injected 0.5 s delay, and model `D` caught that fault far better
than audio alone. The gain disappeared when the commands were shuffled or shifted.

---

## Step by step (Google Colab)

The steps below are also in `colab/ASD3DP_experiment.ipynb`.

### 0. Runtime and storage
- Runtime → Change runtime type → **GPU** (a T4 is enough).
- Colab's local disk (`/content`) is fast but is wiped when the runtime resets. The notebook keeps
  the release on local disk and puts `work/` (features, results, check logs) on Google Drive, so
  results survive a reset.

### 1. Get the code
Upload `asd3dp_mm.zip` to Google Drive, then in Colab:
```bash
!unzip -q /content/drive/MyDrive/asd3dp_mm.zip -d /content/
%cd /content/asd3dp_mm
!pip install -q -r requirements.txt
```

### 2. Set paths
```python
import os
os.environ["RELEASE_ROOT"] = "/content/asd3dp_release"           # data (local disk)
os.environ["WORK_ROOT"]    = "/content/drive/MyDrive/asd3dp_work" # results (Drive)
os.environ["REPO_ROOT"]    = "/content/asd3dp_repo"               # official repo clone
```

### 3. Download the data from Zenodo (DOI 10.5281/zenodo.21313911)
```bash
!python -m asd3dp_mm download --list
```
This prints every file in the record with its size. You need:
- the **annotations** archive (small); and
- the **clipped audio** (`clipped/audio_event_clean/...`). For this experiment only the front
  microphone `ch2` is used. If the archives are split by channel, take only `ch2`.

Full-session WAVs (`all/audio/files`) are **not** needed. Download by pattern; zip and tar files
are extracted automatically and checked against Zenodo's MD5:
```bash
!python -m asd3dp_mm download --include "*annotation*" "*clipped*"
```
(Adjust the patterns to the names `--list` prints.) After extraction, `$RELEASE_ROOT` must contain
`annotations/` and `clipped/`. If the archives extract into a subfolder, point `RELEASE_ROOT` at it.

### 4. Clone the official repository and check the data (stage 1)
```bash
!git clone -q https://github.com/LUDO-Lab-Research/ASD3DP.git $REPO_ROOT
!git -C $REPO_ROOT checkout -q 1c3ab76
!python -m asd3dp_mm check-data
```
Fix any FAIL before continuing. The most likely one: the split was made with release v0.4.1, so
if v0.4.3 renamed a clip path, "all 1,600 split clip files exist" fails.

### 5. Reproduce the audio baseline (stage 2)
```bash
!bash scripts/reproduce_ae.sh
!python -m asd3dp_mm check-repro
```
This runs the repository's own `runner.py` for seeds 23711, 23712 and 23713 (100 epochs, front mic,
1,000 normal training clips, 600 test clips). Use `STORAGE=memory` on a CPU runtime. Finished
seeds are skipped if you rerun.

The gate compares your AUCs with the published ones. GPU training is not bit-for-bit
deterministic, so small differences are expected; the tolerances are in `gates:` in the config.
**If this gate fails, stop: the multimodal stage will not start.**

### 6. Find the annotation columns
```bash
!python -m asd3dp_mm schema
```
This reads the timed G-code (`audio_gcode_sync_full/by_session`), the fault intervals and the
telemetry, and guesses the columns needed: the time in release-audio seconds, the raw G-code line,
and the interval start/end. It prints its guesses and saves them to `work/checks/schema_resolved.json`.
**Read that output.** If a guess is wrong or missing, add the right name to your config:
```yaml
schema:
  gcode_time: <column with release-audio time in seconds>
  gcode_line: <column with the raw G-code text>
  fault_start: <...>
  fault_end: <...>
```
and run it again with `--config your.yaml`.

### 7. Build the 1 s windows (features)
```bash
!python -m asd3dp_mm features
```
For every front-mic clip this makes 10 one-second windows with:
- a 64-band log-mel patch at 16 kHz, plus loudness and spectral centroid;
- the command context at the true alignment and at each test shift;
- a label: **normal**; **anomaly** (overlaps a released fault-active interval by ≥ 0.1 s); or
  **excluded** (inside an anomaly clip but outside every fault interval).

Outputs go to `work/features/`.

### 8. Check alignment (stage 4)
```bash
!python -m asd3dp_mm align
```
Then look at:
- `work/checks/alignment_examples.png`: spectrograms with commanded feed and extrusion drawn on
  top. Loud, high-pitched stretches should line up with high feed.
- `work/checks/lag_per_session.csv`: best loudness-vs-speed lag per session. It should be near 0.
  A consistent non-zero lag means the time column or offset is off.
- `work/checks/command_differences_fault_vs_matched_normal.csv`: how each fault family's commands
  differ from the normal sessions with the same G-code. Large differences predict a
  `protocol_detectable` flag.

### 9. Run all models (about 1–2 h on a T4; my estimate)
```bash
!python -m asd3dp_mm folds    # optional: print the session folds first
!python -m asd3dp_mm run
```
**Folds:** normal sessions are grouped by their G-code file, and rotate through train /
validation / test across 3 folds. A group with fewer than 3 sessions (the single slow-motion normal
session `s0016`) always stays in training. Fault sessions rotate between validation (used to choose
the threshold) and test. Each test session is tested exactly once.

**Threshold:** chosen on validation sessions so that 90% of belt and extruder windows are caught.
Collision is reported separately: no normal session shares its G-code, so its commands-only score
cannot be checked against matched normals.

### 10. Report
```bash
!python -m asd3dp_mm report
```
This writes `work/results/REPORT.md` with figures, plus `metrics.csv`, `comparisons.csv` and
`verdicts.csv`.

---

## Reading the verdicts

`verdicts.csv` has one row per (fault family, multimodal model):

| Column | Meaning |
|---|---|
| `compared_with_normals` | Matched G-code normals, or all normals if none share the G-code |
| `auc_model`, `auc_audio`, `auc_commands_only` | AUCs against those normals |
| `protocol_detectable` | Commands alone separate this family from normal (AUC > 0.60) |
| `vs_audio` | `better` / `worse` / `no clear difference` (95% session-bootstrap CI). Differences smaller than 0.01 AUC are marked `(negligible)` |
| `vs_commands_only`, `vs_adding_scores`, `timing_matters` | Comparisons 2, 3 and 4 |
| `interpretation` | One-line summary, see below |

| Interpretation | Meaning |
|---|---|
| beats audio using time-aligned commands | The result you want: better than audio, commands alone can't detect the fault, and shuffling the commands within a session removes the gain |
| beats audio, but not via moment-to-moment command timing | Better than audio, but the gain survives within-session shuffling, so it isn't about matching sound to the current command |
| gain likely from session/protocol information in the commands | Commands alone detect this fault, and timing doesn't matter: likely leakage |
| beats audio; commands alone also detect this protocol | Real timing effect, but on a fault whose commands already differ |
| no evidence multimodal beats audio | — |

The transition analysis (`far_by_transitions.png`, and the `far_per_h|transitions ...` rows in
`comparisons.csv`) tests your hypothesis directly: does context reduce false alarms most in windows
with many command transitions?

---

## Files

```
asd3dp_mm/
  README.md                 this file
  requirements.txt
  configs/default.yaml      every setting (paths, features, folds, models, gates)
  colab/ASD3DP_experiment.ipynb
  scripts/reproduce_ae.sh   stage 2: official autoencoder baseline
  asd3dp_mm/
    __main__.py             command line (python -m asd3dp_mm <stage>)
    download.py             Zenodo listing and download
    checks.py               stages 1, 2, 4
    schema.py               column discovery
    gcode.py                G-code parser and window context
    features.py             windows, log-mel, labels
    folds.py                session-disjoint folds
    models.py               A_knn, A_ae, P, B, C, D
    run_mm.py               training, scoring, context conditions
    evaluate.py             metrics, bootstrap, verdicts, figures, report
  tests/
    make_synthetic.py       fake release for testing
    test_pipeline.py        unit tests + end-to-end synthetic run
```

## Design choices and limitations

- **Windows come from the released event-clean clips.** This is the same audio as the paper's
  baselines, but it means idle periods and start/stop moments are not covered (normal clips lie
  entirely inside printing-motion windows). Covering those would need the full-session WAVs.
- **Command times are estimates.** The release interpolates them from G-code byte positions, with
  one constant offset per session and no drift correction (paper Section 4.1). The lag and shift
  tests exist because of this.
- **Window labels for belt and extruder come from rule-derived intervals**, not human-verified
  events. Collision intervals are human-reviewed by one annotator.
- **One printer build.** Results do not show generalisation to other printers; the authors'
  ASD3DP-DG release (three builds) would be the next test.
- **The paper's AE numbers come from 100-epoch runs on GPU.** The reproduction gate allows for
  non-deterministic GPU training.
- The multimodal stage uses 16 kHz windows and its own models; its audio-only references (`A_knn`,
  `A_ae`) are therefore **not** the paper's AE. Every multimodal model is compared with an
  audio-only model built the same way.

## Tests
```bash
python -m pytest -q tests      # about 1 minute on CPU, no real data needed
```

## Safety
ASD3DP is a research dataset. Do not use a model from this code as the sole basis for printer
safety control.
