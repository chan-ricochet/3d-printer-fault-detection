# BeltWatch | Does motion context reduce false alarms in 3D-printer audio?

This is a supervised binary classification experiment on ten-second windows. It uses a student-defined split of ASD3DP v0.4.3. The output is a clip-level alarm for abnormal belt tension during no-filament motion. The project tests whether ordinary controller state helps interpret sound, and whether that benefit depends on the state matching the audio in time.

## 1. Start here on Windows

1. Extract the entire project into a short local path such as C:\BeltWatch. Open the directory containing this file in VS Code. Keep datasets out of OneDrive and Git.
2. Install 64-bit [Python 3.12](https://www.python.org/downloads/windows/), [7-Zip x64](https://www.7-zip.org/), and the Microsoft Python and Jupyter extensions in VS Code. Budget 35 GB free on an NTFS drive for selective extraction. Manual full extraction can need 70 GB or more.
3. In Terminal > New Terminal (PowerShell), run these from the project directory. The explicit interpreter avoids PowerShell activation policy issues.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe preview.py
```

For GPU training on the RTX 3050, use the [PyTorch selector](https://pytorch.org/get-started/locally/) with Windows, Pip, Python and a CUDA option supported by your installed NVIDIA driver. Run its install command with the prefix `.\.venv\Scripts\python.exe -m pip` in place of pip or pip3, before installing requirements. If already on CPU, use the selector in a fresh virtual environment. Check with:

```powershell
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

CPU also works. The preview should show (8, 64, 250), (8, 5) and three successful optimizer steps. Open preview_output/listen.png. For a notebook workflow open Start_here.ipynb, select the .venv kernel, then use its switches. The terminal workflow below is equivalent. Pick one workflow to avoid repeated training.

## 2. Get the dataset

[Zenodo release](https://doi.org/10.5281/zenodo.21313911) · [Authors' repository](https://github.com/LUDO-Lab-Research/ASD3DP) · [Annotation schema](https://github.com/LUDO-Lab-Research/ASD3DP/blob/main/docs/ANNOTATION_SCHEMA.md)

Commands below use the same explicit interpreter. Start with metadata so you can diagnose any release differences before the large transfer.

```powershell
.\.venv\Scripts\python.exe download.py annotations
.\.venv\Scripts\python.exe prepare.py --check
```

Inspect cache/audit.csv. Expected counts are 16 sessions, 687 normal and 2,352 abnormal clips. Review the printed feature variation. The two speed columns use the original controller units. The last three measure reported travel per second. Inspect the missing values per session in the notebook or CSV. If these checks pass:

```powershell
.\.venv\Scripts\python.exe download.py audio
.\.venv\Scripts\python.exe prepare.py
```

The downloader checks Zenodo's file checksums and can resume .part files when the server supports ranges. It extracts session CSVs and only the required front microphone WAVs. Leave all five audio parts together. There is no need for the all-session audio volumes. The cache is rebuilt atomically as cache/features.npz. Repeat preparation after changing any feature code. Preserve the same prepared data for all model comparisons.

### Manual path if the API is blocked or interrupted

Download these **six files** using the release page above and put them directly in the project's archives folder. Their combined size is about 23.5 GB. Confirm checksums against Zenodo before offline extraction. For an MD5 entry, use `Get-FileHash .\archives\filename -Algorithm MD5` with its real name.

```text
asd3dp_annotations.7z.001
asd3dp_clipped.7z.001
asd3dp_clipped.7z.002
asd3dp_clipped.7z.003
asd3dp_clipped.7z.004
asd3dp_clipped.7z.005
```

```powershell
.\.venv\Scripts\python.exe download.py annotations --local
.\.venv\Scripts\python.exe prepare.py --check
.\.venv\Scripts\python.exe download.py audio --local
.\.venv\Scripts\python.exe prepare.py
```

If using the 7-Zip GUI, extract each group's .001 into data/ once, preserving folders. The code searches under that root for annotations/clip/event_clean_manifest.csv, annotations/session/telemetry_sync/by_session/asd3dp_sNNNN.csv and WAV basenames listed in the manifest. For an external drive run prepare.py with `--root D:\ASD3DP`. Use the same flag with --check. For the notebook listening cell, update the data path if using an external drive.

## 3. Train and test

First test a short training run on validation only. Then fix your configuration, run the four folds and evaluate. In the pilot, expect a CSV and a .pt under pilot/.

```powershell
.\.venv\Scripts\python.exe train.py --fold 1 --mode fusion --epochs 2 --out pilot
.\.venv\Scripts\python.exe train.py
.\.venv\Scripts\python.exe evaluate.py
```

The main training command fits audio, motion and fusion on four groups and writes 12 checkpoints in models/. Each contains its training normalization, best validation epoch, validation cutoff and data fingerprint. Run a specific missing fit after an interruption with e.g. `train.py --fold 2 --mode audio`. Keep identical settings and code for all fits. Use --batch 16 if memory is tight. An optional seed repeat uses `train.py --seed 43 --out models43` then `evaluate.py --models models43 --out results43`. Keep all seeds in the report.

To replay an example after training, copy a clip_uid from cache/audit.csv. The following picks a random one automatically:

```powershell
$clip = (Import-Csv .\cache\audit.csv | Get-Random).clip_uid
.\.venv\Scripts\python.exe predict.py $clip
```

Scores are raw logits. Compare each to its own cutoff. The replay uses the fold that excluded this clip's entire session during fitting and validation. The notebook also plays the sound.

## 4. Study plan

- prepare.py reads channel ch2. Both classes run without filament. Exclude loaded printing, collisions and extruder faults. Preserve the authors' benchmark labels, including any boundary clips.
- For each 10 s waveform, resample from 48 to 16 kHz. A 25 ms Hann window, 10 ms hop and 512-point FFT produce a power spectrogram. Project onto 64 Mel bands from 40 to 7,800 Hz. Average every four frames, then take 10 log10 of power plus a small floor. The result is a 64 by 250 image. Frequencies above 8 kHz are lost.
- For each session, take the latest reported gcode_move_speed, toolhead_x and toolhead_y on a 20 Hz grid in [start, start+10). Use release_time_seconds. Controller states may be sparse and persist until updated. Compute speed mean and population SD, sum of absolute X increments/10, sum of absolute Y increments/10 and sum of Euclidean XY step lengths/10. These are approximations derived from status updates. Only these five features enter the motion encoder.
- Never pass file names, labels, fault intervals, session, elapsed time, protocol or speed-profile identifiers to a network. Motion features can still encode collection protocols. A strong motion-only result is evidence to investigate this possibility.
- The four blocks in prepare.py are fixed. Slow block 0 has healthy session 16 and belt sessions 29–31. Fast blocks 1, 2 and 3 pair healthy sessions 17, 18 and 19 with belt sessions 20–22, 23–25 and 26–28 respectively. Each test block has one normal and three belt sessions. Validation blocks for tests 0,1,2,3 are 1,2,3,1. The other eight sessions train the model. This makes the slow block a speed-shift stress test. Draw conclusions for it separately.
- Fit per-band audio normalization and per-feature imputation (median) and normalization on training sessions alone. A session with over 10% missing observations in any derived feature triggers a data check. Use weights giving equal total influence to each class and equal influence to each session within a class.
- train.py defines the CNN, MLP, concatenation and binary head. Defaults are AdamW, learning rate 0.001, weight decay 0.0001, 32 clips/batch, 15 epochs maximum, early stopping after 4 epochs without better validation AUROC, seed 42 plus fold. All models use weighted binary cross-entropy with logits.
- evaluate.py adds a timing control. For each held-out session it circularly shifts the standardized motion vectors by a random nonzero number of clips, preserving that session's values. It applies the trained fusion model with its original cutoff. One shift is an exploratory diagnostic. A periodic toolpath could make it weak.
- The official DCASE baselines trained on normal clips and used audio alone. This is a separate supervised experiment with known abnormal examples, a different subset and different splits. Direct score comparisons to the paper would be misleading.

## 5. Read the results

| File in results/ | Use |
|---|---|
| by_fold.csv | TP, FP, TN, FN, AUROC, F1, FPR, recall and retrospective FPR90 by model and held-out group |
| paired.csv | Audio minus fusion and shifted minus fusion FPR90 in percentage points |
| means.csv | Unweighted mean of the four fold metrics, each fold counted once |
| sessions.csv | Inspect which sessions triggered false alarms and misses |
| predictions.csv | One held-out score and threshold per clip per condition |
| learning_curves.csv | Train loss and validation AUROC for each epoch |
| comparison.png | Three panels for a presentation |

The main comparison uses the lowest empirical test ROC false-positive rate at **at least** 90% recall. This is a retrospective ranking metric. Ties and finite samples may give slightly higher recall. The separate operational comparison sets the largest logit cutoff giving at least 90% validation recall, then applies it unchanged to test sessions. Report actual test recall and FPR together. FPR = FP/(FP+TN). Recall = TP/(TP+FN). False alarms are counted per clip. The data do not establish alarms per hour during continuous printing.

A positive audio-minus-fusion difference favours fusion. Inspect all four differences, show fast and slow separately, and discuss whether aligned motion also beats shifted motion and motion alone. A negative result answers the research question. Only four healthy sessions and one printer are available. Adjacent clips are correlated. Avoid treating thousands of clips as independent experiments or claiming generalization to new printers. The published belt intervals are rule-derived. Controller timing is approximate and could encode how the labels were selected.

## 6. Troubleshooting and verification

- The included preview uses two recordings from the authors' synchronization demo. It tests audio, telemetry, forward/backward passes and a plot. No preview checkpoint is used in the main study.
- Full Zenodo access was restricted from the development workspace. The full-release parser follows the published split columns and the demo telemetry fields. Run --check first. If a column is missing, inspect the printed schema and confirm that the timestamp uses release-audio seconds before mapping aliases. Preserve the same feature definitions. Do not substitute fault-annotation fields.
- A 403 from Zenodo means the service declined the request. Try the release page in your own browser. If access remains restricted, use the site's support link. A blocked download cannot be resolved by training on the two preview sessions.
- For a checksum error move the named damaged part aside and run the same command again. If 7-Zip fails check the filenames, all five parts, free storage and 7-Zip installation. The .001 file automatically opens the other volumes.
- If a cache or model fingerprint differs, regenerate all corresponding checkpoints in a fresh folder. Keep the report's results together with the original code and `.\.venv\Scripts\python.exe -m pip freeze > environment.txt`.

## Attribution

JeongSik Kim, JongWoo Sung, HyeonJun Bae, BoRyeon Kim and JiAn Lee. [ASD3DP: A Process-Aligned Dataset for Soft and Hard Anomaly Detection in FFF 3D Printing](https://dcase.community/documents/workshop2026/proceedings/DCASE2026Workshop_Kim_5.pdf), DCASE 2026. Data DOI [10.5281/zenodo.21313911](https://doi.org/10.5281/zenodo.21313911). The authors [license recordings, annotations and dataset metadata under CC BY 4.0](https://github.com/LUDO-Lab-Research/ASD3DP/blob/main/LICENSE_NOTICE.md). [License text](https://creativecommons.org/licenses/by/4.0/).

Preview files are adapted from the [LUDO Lab public demo](https://asd3dp.ludo-demo.com/). Sessions asd3dp_s0012 and asd3dp_s0027, channel ch2, intervals [170,180), [200,210), [230,240), [260,270) seconds. Lossless FLAC audio was cut into mono 48 kHz PCM16 WAVs. Telemetry was filtered to early motion updates and four columns. Clip metadata was abridged to preview.csv. No author endorsement is implied. Include these credits if sharing the preview.
