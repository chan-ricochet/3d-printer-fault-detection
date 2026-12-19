# BeltWatch Temporal

From the BeltWatch PowerShell prompt with your existing virtual environment active, extract the ZIP once so that the script is in BeltWatch_Temporal.

    python .\BeltWatch_Temporal\temporal.py

Replay needs NumPy, pandas and scikit-learn. The bundled replay folder contains the results. For local audio inference with both microphones and regenerated telemetry, see BASELINE.md for data layout, dependencies, licenses and source attribution. Use this command for the new detector.

    python .\BeltWatch_Temporal\temporal.py --raw --logs --batch 1

This writes fresh_logs. The frozen encoder weights download on the first uncached raw run. Replay uses the original published SSLAM distances and archived event counts. Real WAV inference for the full split still needs local verification.

## Decisions

The healthy reference bank has 1,000 clips. Evaluation uses the same 600 clips in 25 other sessions. Each of the 300 faults is a positive example for binary detection. The per-fault rows pair 100 positive clips with the same 300 healthy clips.

For each print, order observations by numerical clip suffix. Combine half the current telemetry-adjusted score with half the median of up to 15 preceding observed scores. Use the current score on the first clip. Raise an alarm above 1 or whenever the current score exceeds 1.35. Only past scores enter the history. Use one PrintMonitor per print and call update(ordinal, score) in order. Never mix prints. A new mild fault may take several observations to trigger and an alarm may persist after recovery.

| Replay method | TP | TN | FP | FN | F1 |
|---|---:|---:|---:|---:|---:|
| Original context |287|278|22|13|94.25%|
| Temporal context |290|289|11|10|96.51%|
| Temporal fixed audio blend |290|290|10|10|96.67%|
| Context with gap resets |287|282|18|13|94.88%|

Temporal context detected 100 belt, 90 extrusion and 100 collision clips. The fixed audio blend uses the same history and a constant margin. See replay/metrics.csv for all controls, predictions.csv for clip decisions, changes.csv for context reversals, alarms_by_session.csv for clustering and sensitivity.csv for alternative weights and history lengths.

## Interpretation

Exploratory post-processing. We inspected errors, tried history lengths 3, 7 and 15, weights near one third and one half, alternate blends and a lower decision threshold on these same test data. Freeze the rule before collecting new results. Each session has a single test label and just three sessions supply healthy clips. There are 449 gaps among 575 successive within-session pairs. Temporal rows carry history across those gaps. Contiguous rows reset on nonconsecutive IDs. The observed benefit may depend on persistent labels and uneven sampling. Validate on new continuous recordings with fault onset and recovery, including detection delay and alarms per healthy hour. Compare the same history with and without telemetry.
