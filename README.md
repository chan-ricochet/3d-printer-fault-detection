# BeltWatch: Temporal SSLAM and Printer Telemetry for Fault Detection in 3D Printing

Mohamed Suhail Shajahan, Chandrika Mohan · CentraleSupélec, Université Paris-Saclay · December 2026

BeltWatch detects mechanical faults in a 3D printer (abnormal belt tension, extrusion failure, toolhead collision) from sound. It keeps the frozen SSLAM residual detector of Kim et al. (DCASE 2026) and changes only the decision. Printer telemetry adjusts how two microphone views are blended and how much margin a busy clip gets. A short per-print memory then requires a moderate deviation to persist before raising an alarm.

| Evaluation | Detector | F1 | False alarms | Missed faults |
|---|---|---:|---:|---:|
| A: published split, 600 test clips | Residual SSLAM (baseline) | 94.16% | 26 | 10 |
| | **BeltWatch** | **96.51%** | **11** | **10** |
| B: four-fold validation, 9,067 clips | Residual SSLAM (baseline) | 89.98% | 957 | 1 |
| | **BeltWatch** | **91.57%** | **792** | **0** |

Evaluation A is exploratory: the history length and weight were chosen on those same 600 clips. Full details are in the project report.

## What is in this release

```
BeltWatch_release/
├── README.md                  this file: maps every result to its code status
├── beltwatch_temporal/        final model (BeltWatch)
├── earlier_experiments/
│   ├── gcode_study/           audio + G-code study (asd3dp_mm)
│   ├── context_fusion/        context CNN, gated fusion and residual CNN
│   ├── noise/                 autoencoder and VAE noise experiments
│   └── belt_fusion/           belt-only audio/motion fusion CNN
└── results/
    └── BeltWatch_All_Model_Results.csv   every number in the report
```

## Reproduce the final model (evaluation A)

Needs Python 3.10 or later with NumPy, pandas and scikit-learn. No dataset download is needed: the replay uses the released Run 21 SSLAM distances (`published_scores.csv`) and stored telemetry event counts (`split.csv`).

```
cd beltwatch_temporal
python temporal.py
```

The script rewrites `replay/`. `replay/metrics.csv` holds every evaluation-A row of the report: all eight decision rules, the per-fault rows, and the gap-reset variants (`contiguous_*`). `replay/sensitivity.csv` holds the history-length sweep (3, 7 and 15 clips, weights 1/3 and 1/2).

To recompute from audio and logs instead of the stored scores, use `python temporal.py --raw --logs --batch 1`. This needs the ASD3DP clipped audio (rear CH1 and front CH2), the synchronized telemetry, PyTorch, SciPy, soundfile and safetensors. The SSLAM checkpoint (about 344 MiB) downloads on first use. See `beltwatch_temporal/BASELINE.md` for the data layout. The raw path has been checked on synthetic audio but not yet re-run on the full split.

The decision rule is `PrintMonitor` in `temporal.py`: half the current telemetry-adjusted score plus half the median of up to 15 earlier scores from the same print, with an alarm when the result exceeds 1 or immediately when the current score exceeds 1.35. Use one monitor per print and feed clips in order.

## Where each result comes from

Section names follow the `section` and `experiment` columns of `results/BeltWatch_All_Model_Results.csv`. The last column points to the report (Table 2 lists every approach).

| Result | Code | Status | Report |
|---|---|---|---|
| Main comparison, A: 8 SSLAM decision rules | `beltwatch_temporal/` | Included, reproducible | Tables 3 and 5 |
| Gap sensitivity, A | `beltwatch_temporal/` | Included, reproducible | Section 7 |
| History sensitivity, A | `beltwatch_temporal/` | Included, reproducible | Section 7 |
| By fault, A | `beltwatch_temporal/` | Included, reproducible | Table 4 |
| Rear-only SSLAM, A | `beltwatch_temporal/` | Included; computed from `published_scores.csv` but not written to `metrics.csv` | Table 5 |
| Main comparison, gap sensitivity, by fault and by fold, B (9,067 clips, 4 folds) | not included | Results only | Tables 3–6, Figure 2 |
| Published benchmark (paper rows) | none needed | Quoted from Kim et al., Tables 3 and 4 | Table 3 caption |
| G-code study (1 s windows, 9,066 clips, 3 folds, shifts and shuffles) | `earlier_experiments/gcode_study/` | Included; outputs were written to Google Drive and are not bundled | Table 2 |
| Belt detection (audio, motion, fusion, shifted motion) | `earlier_experiments/belt_fusion/` | Included; re-run to regenerate `results/` | Table 2 |
| Paper autoencoder reproduction (clean) | `earlier_experiments/gcode_study/scripts/reproduce_ae.sh` | Included; runs the authors' official code | Table 2 |
| Autoencoders under noise (AE, denoising AE, VAE, denoising VAE at 20/10/0 dB) | not included | Results only | Table 2 |
| Context CNN, gated fusion runs, residual CNN | not included | Results only | Table 2 |
| Four-class diagnosis | not included | Results only | Table 2 |

Code for experiments marked "not included" is not part of this release. Their results are reported for completeness and were not used to select the final model. The one exception that matters for the report's claims is evaluation B, which uses the same decision rule as `beltwatch_temporal/` with session-disjoint reference banks and thresholds rebuilt in each of four folds.

An earlier version of the final model, the telemetry blend without memory, was developed separately. Its results are the `context` rows of `beltwatch_temporal/replay/metrics.csv`, so its code is not repeated here.

## What the earlier experiments showed

Learned fusion of audio and printer context did not outperform audio alone. In the belt-only study, motion shifted in time scored almost as well as aligned motion (94.06% vs 94.40% F1), so the apparent gain came from session-level cues rather than from timing. This is why the final model applies context as a decision rule on a frozen detector. Report Table 2 summarises every approach.

## Data and licences

- Dataset: ASD3DP v0.4.3, LUDO Lab, Zenodo doi:10.5281/zenodo.21313911. Recordings, annotations and metadata are licensed CC BY 4.0. The short WAV clips in `earlier_experiments/belt_fusion/preview/` come from this dataset.
- Baseline: Kim et al., "ASD3DP: A process-aligned dataset for soft and hard anomaly detection in FFF 3D printing", DCASE 2026, and the Run 21 reference implementation at https://github.com/LUDO-Lab-Research/ASD3DP.
- Encoder: SSLAM (Alex et al., ICLR 2025), pretrained weights downloaded at run time.
- `beltwatch_temporal/LICENSE.txt` covers the final model's code.

## Known limitations

- Only 19 sessions contain healthy clips, and each session holds a single labelled condition, so the per-print memory can draw on earlier clips from the same faulty print.
- A fixed audio blend with the same memory matches BeltWatch (one fewer false alarm in A, five fewer in B), so the added value of telemetry is not established.
- Results come from one printer. A deployment study should measure detection delay and false alarms per healthy hour on new prints and machines.

## Additional file locations

These links point to the scripts added since the release described above, including the experiments marked “not included” in the original table.

| Experiment | Files |
|---|---|
| Full validation (B, 9,067 clips) | [full_dataset.py](beltwatch_temporal/full_dataset.py) |
| SSLAM baseline and ablations (B) | [published_sslam_baseline.py](beltwatch_temporal/published_sslam_baseline.py) |
| Four-class diagnosis | [multifault.py](earlier_experiments/belt_fusion/multifault.py) |
| Knowledge distillation | [distill.py](earlier_experiments/belt_fusion/distill.py) |
| Residual and variational models | [residual_vae.py](earlier_experiments/belt_fusion/residual_vae.py) |
| Context CNN and gated fusion | [context_study_fixed.py](earlier_experiments/context_fusion/context_study_fixed.py), [gated_study.py](earlier_experiments/context_fusion/gated_study.py) |
| Residual CNN and calibration | [beltwatch_residual.py](earlier_experiments/context_fusion/beltwatch_residual.py), [calibrate_beltwatch.py](earlier_experiments/context_fusion/calibrate_beltwatch.py) |
| Autoencoders under noise | [noise_study.py](earlier_experiments/noise/noise_study.py) |
| Local G-code study | [run_local.py](earlier_experiments/gcode_study/run_local.py) |
| Python dependencies | [requirements.txt](requirements.txt) |
