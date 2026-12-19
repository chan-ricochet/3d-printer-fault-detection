# BeltWatch | Telemetry-adjusted SSLAM fault detection

## Result on the fixed 600-clip ASD3DP test set

The proposed detector adjusts the scores of a frozen SSLAM encoder using synchronized printer events. This is an exploratory extension of Kim et al. (DCASE 2026), Table 4. We used the original Run 21 per-clip distances and healthy training thresholds, together with the event counts from the BeltWatch context experiment. We retained all faults and normal clips. The comparison uses the authors' seed 13711 split with 1,000 normal training clips from 16 sessions and 600 test clips from 25 different sessions. Each of the three fault families contributes 100 test clips. The other 300 clips are healthy.

| Method | AUROC | pAUC | Precision | Recall | F1 | False alarms | Misses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Published residual | 98.95% | 95.89% | 91.77% | 96.67% | 94.16% | 26 | 10 |
| Residual with 5% margin | 98.95% | 95.89% | 93.14% | 95.00% | 94.06% | 21 | 15 |
| Fixed blend with 5% margin | 98.93% | 95.88% | 92.56% | 95.33% | 93.92% | 23 | 14 |
| Telemetry-adjusted blend | 98.90% | 95.68% | 92.88% | 95.67% | 94.25% | 22 | 13 |

The adjusted rule reduced the false positive rate from 8.67% to 7.33% and raised F1 by 0.097 percentage points using unrounded values. It correctly cleared four healthy clips in sessions 15 and 19, and missed one additional belt fault in session 29 and two extrusion faults in session 32. Collision recall stayed at 100%. The net change was one more correct decision in 600. Only three sessions supply healthy test clips. Prior exploratory work included this dataset. Independent sessions would be needed to establish a reliable improvement. The margin-only control achieved the fewest false alarms, so the reduction relative to the published result cannot be attributed entirely to telemetry.

## Reproduce the reported comparison

In the existing BeltWatch PowerShell virtual environment, extract this folder under BeltWatch. Run from BeltWatch.

    python .\BeltWatch_SSLAM\benchmark.py

Only pandas, numpy and scikit-learn are needed for replay. Results are in replay_results. The script replays genuine released audio scores, with no new encoder training. Predictions and changed_decisions are one row per clip. The fault-specific metrics reuse all 300 healthy test clips in each comparison. pAUC is standardized at maximum FPR 0.10. F1 treats a fault as positive.

## Recompute from audio and logs

    python -m pip install soundfile safetensors
    python .\BeltWatch_SSLAM\benchmark.py --raw --logs

Use the existing PyTorch and SciPy installation. This path requires the data folder containing CH1 and CH2 WAVs, synchronized telemetry and multifault/audit.csv. The script can extract missing channel files using 7-Zip if the clipped archive volumes are present under archives and there is one matching *clip*.001 starting volume. Otherwise extract the clipped audio into data. On the first run the script downloads the SSLAM checkpoint (~344 MiB) into cache and checks its SHA-256. It uses CUDA when available. Add --batch 1 if GPU memory is limited. Keep the same batch size when resuming to reuse the same cache entries.

The --raw option computes separate rear and front embeddings, fits the normal reference bank and recomputes distance thresholds. Its results go to raw_results. Inspect the printed maximum deviations and compare the reference row with the paper before reporting this run. Numerical differences can change borderline classifications. The raw extractor was checked with real SSLAM weights on synthetic WAV pairs. The full benchmark result above was obtained by replay. The --logs option recomputes event counts from raw telemetry. Omit it to use the bundled counts. The cached event counts are the only inputs drawn from the previous supervised experiment. They are computed from printer states without using its learned scores, labels or thresholds.

## Detector

1. Process each 10-second pair in CH1 rear, CH2 front order using 16 kHz PCM16 audio, 128-bin log filterbanks, SSLAM layer 12, temporal average over 64 patches and concatenation of eight frequency bands. The residual embedding is rear minus 0.5 times front.
2. For each view use Euclidean distance to the nearest healthy training embedding. Divide by the 95th percentile of the corresponding leave-one-out training distances. The published residual and rear thresholds are 1.714648962 and 1.833893061. Call the resulting ratios R and B.
3. At 20 Hz, count speed changes of at least max(300, 20% of previous speed), X/Y direction reversals after ignoring movements of at most 0.05, and extrusion status changes across velocity 0.05. If any stream has less than 90% coverage, use the median event count from healthy training clips. That median is 36 from 997 complete training clips. Eight test clips used the fallback.
4. Let a = sqrt(clip(events / 36, 0, 4)) and w = 0.25 / (1 + abs(a - 1)). Compute S = ((1 - w) R + w B) / (1 + 0.05 a). Raise an alarm when S > 1. The 25% maximum rear weight and 5% nominal margin are design choices. The fixed control sets a = 1 for every clip. The margin-only control uses R / 1.05. All four decisions use the same test clips.
5. The extra margin allows more audio variation during frequent transitions. The weight favors the residual reference when activity differs from its healthy median. This is a score-level modification. It changes the deployed threshold and the score ranking. The detector never consumes session identifiers or fault labels as features.

## Sources and attribution

- Kim et al., ASD3DP, DCASE 2026, Tables 3 and 4. https://dcase.community/documents/workshop2026/proceedings/DCASE2026Workshop_Kim_5.pdf
- ASD3DP contributors, data and metadata under CC BY 4.0, https://creativecommons.org/licenses/by/4.0/ . Dataset https://doi.org/10.5281/zenodo.21313911 . The split file reduces the train/test manifests to clip and session IDs, filenames, fault type and membership, and adds derived telemetry counts.
- Official experiment repository https://github.com/LUDO-Lab-Research/ASD3DP/tree/1c3ab760a8f37f11bea411a0143310135aeb3f7c/runs . See splits/dcase2026_seed13711 and pretrained_encoder_knn/results/rear_front/run21_file_scores.csv plus pretrained_encoder_knn/results/run21_label_free_f1.csv. published_scores.csv pivots the two released distance columns by clip ID. The repository MIT notice is included.
- SSLAM weights by ta012 at https://huggingface.co/ta012/SSLAM_pretrain . The weights are downloaded separately for raw inference. The implementation uses the authors' input normalization, pooling and verified model checksum.
