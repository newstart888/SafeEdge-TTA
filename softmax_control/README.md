# Same-score threshold comparison on the Washington recordings

This follow-up compares the calibration rule for maximum-softmax temporal voting after the original Washington analysis. It uses the original frozen ResNet-18 predictor, 16-frame history, vote amplitude, 4,000 source calibration draws, target recordings and source monitors. Both rules test the same scalar confidence and return the same frozen or full-vote prediction for a given routing decision. The original [transfer protocol](../transfer/protocol.md) and its three-selector [exposure audit](../holdout_audit/README.md) retain their original scope. The [retrospective protocol](PROTOCOL.md) was written before computing the new empirical results.

From the repository root run:

```sh
python softmax_control/analyze.py --out rebuilt/softmax
```

This reconstructs [all 300 method-by-recording rows](generated/per_recording.csv), the [paired results and exposure counts](generated/summary.json) and the [manuscript table row](generated/softmax_rows.tex). The two blank bounds in that row reserve the original calibration guarantee and the original three-selector simultaneous audit for rules to which they apply. The independent source monitors remain the same for all 150 recordings. A monitor entry that changed on multiple frames contributes once per recording.

The empirical cutoff corrected 225 frozen errors and lost 42 correct predictions. The tolerance cutoff corrected 213 and lost 42. The accuracy difference (empirical minus tolerance) was 0.181 percentage points, with a paired 95% object-bootstrap interval of [0.075, 0.306]. Both rules stayed within 5% realised change on each monitor in all 150 recordings. Across the 8,000 previously used audit draws, 406 were eligible under the empirical cutoff and 368 under the tolerance cutoff. These two sample counts are descriptive. An audit draw counts as eligible as soon as its frozen score passes the threshold, even if voting retains its original prediction throughout the observed recordings.

## Reconstructing inputs

[scores.npz](records/scores.npz) contains four one-dimensional arrays of maximum softmax probabilities. The calibration layer uses the original 4,000 ImageNet samples in draw order. The two source monitors follow the bank-specific row order in [the monitor manifest](../transfer/locked/monitors.csv). The 6,644 target scores follow [the Washington frame manifest](../transfer/locked/targets.csv). The full and frozen predictions and unrestricted source change masks come from the [original replay](../transfer/records/). The analysis checks every tolerance-route target prediction, both complete eligibility masks, and every recording-by-monitor change mask against that replay.

For reproduction directly from image encodings, reconstruct the historical ResNet-18 head and ImageNet features following the [source evidence guide](../evidence/README.md). Reconstruct the Washington target logits with [the predictor study's licensed-data workflow](../predictor_study/README.md). With those caches, run:

```sh
python softmax_control/extract_scores.py --history-cache /path/to/iteration/imagenet/cache --target-cache /path/to/predictor_cache/r18.npz --out rebuilt/softmax_scores
```

[Input provenance](records/provenance.json) gives the head and feature hashes, protocol digest, original CSV hashes and scalar-score artifact hash. This verification uses the original historical features for the source monitors and verifies all target frozen winners against the transfer replay. Reader-facing analysis uses only scalar scores, class predictions, manifests and packed change masks.
