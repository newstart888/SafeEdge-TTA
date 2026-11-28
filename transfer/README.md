# Washington external recording test

The [protocol](protocol.md) and [locked inputs](locked/) describe the pre-inference target selection, thresholds, source monitors and statistics. The [results](generated/summary.csv) include both fixed monitors and every prespecified policy. All recordings, including those where either route lost correct predictions, are included in [recordings.csv](generated/recordings.csv). Each row reports the analytic bound on the **source** law where applicable, even when the bank column identifies a separate validation bank. A blank bound means the method has no assigned certificate. Blank empirical eligibility for full methods means no thresholded eligibility set was used.

## Numerical reproduction

From the revision root, with the dependencies in requirements.txt:

```sh
python transfer/summarize.py --out washington_rebuilt
python transfer/plot_transfer.py --out washington_rebuilt
```

The source of the main table is `records/predictions.csv` (actual native winners) and `records/ever_masks.csv` (the exact union over all served histories on each recording). The hexadecimal mask stores the most significant bit first. `records/eligibility.csv` reports the static admission decision for every monitor position. `generated/paired.csv` reports tolerance-minus-empirical and other comparisons in percentage points. `generated/across_recording_union.csv` is a post hoc diagnostic taking the bitwise union over recordings with the original history resets. It is distinct from the pre-specified per-recording rates.

## From the original RGB data

1. Download the [cropped evaluation archive](https://rgbd-dataset.cs.washington.edu/dataset/rgbd-dataset_eval/rgbd-dataset_eval.zip) from the [Washington dataset project](https://rgbd-dataset.cs.washington.edu/dataset.html). Use the archive with SHA-256 `ea6c13eb7e9302dc3a438524f06179787fa39eb27d6cb3b4af0d9bb3631ad023`. The script reads the ZIP directly. Preserve the distributor's non-commercial research and education terms.
2. Obtain the ILSVRC2012 train and validation images under the [ImageNet access terms](https://www.image-net.org/download.php) and arrange them as `train/<synset>/<image>` and `val/<synset>/<image>`. Only the 4,000 monitor positions listed in `locked/monitors.csv` are needed to replay the frozen rules on these banks. Alternatively use the historical feature cache. The three thresholds and amplitude in `locked/rules.json` are transfer parameters from the earlier ImageNet calibration. The independently implemented verifier checks them against calibration and anchor features. The complete historical calibration manifests and extraction instructions are in [the evidence guide](../evidence/README.md).
3. Install a matched torch/torchvision pair. The recorded run used torch 2.7.1 with torchvision 0.22.1, CUDA 12.8 and official ResNet18 ImageNet1K V1 weights. The `--device cpu` option supports CPU inference. The first model initialisation can download its official weights. Then run:

```sh
python transfer/evaluate.py /data/rgbd-dataset_eval.zip --imagenet /data/ilsvrc2012 --output washington_records
python transfer/summarize.py --raw washington_records --out washington_rebuilt
python transfer/plot_transfer.py --raw washington_records --out washington_rebuilt
```

With the original archive and cache, use `--history-cache /path/to/iteration/imagenet/cache` in place of `--imagenet`. The original run used archived monitor features and newly encoded Washington images. To recheck the inference with a separate implementation on the recorded numerical stack:

```sh
python transfer/verify_transfer.py /data/rgbd-dataset_eval.zip --cache /path/to/iteration/imagenet/cache --report independent_check.json
```

This verifier re-encodes target images, recomputes source order statistics, checks all published decisions and monitor masks and independently verifies summary statistics. Tensor operations on different backends can change a tiny number of near ties. Use the locked numerical cutoffs with the specified encoder. When changing the numerical score implementation, check its order statistics or recalibrate on the declared source population. The largest observed cutoff/amplitude recalculation difference is recorded in [the independent check](generated/independent_check.json).

Membership was fixed with `freeze.py` before inference. The initial lexical join found 12 categories; two incompatible word senses were removed in a documented metadata-only amendment before any classifier run. The definitive target manifest contains 150 complete recordings and 6,644 crops. The pre-score lock is local, not an externally timestamped registration. Readers rerunning the frozen study can directly use the checked-in manifests.


The main table additionally reads the [later independent source qualification](../holdout_audit/summary.json) to report the three simultaneous audit limits. This column uses a new 8,000-draw bank and was added after the locked Washington transfer. All target predictions and per-view masks still come from the original recording records.
