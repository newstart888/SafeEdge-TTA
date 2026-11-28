# Causal predictor and backbone sensitivity on the Washington recordings

This follow-up reused the 150 external recordings after the first Washington result had been examined. All 6,644 labeled frames, 50 objects and three elevations per object enter the analysis. See [PROTOCOL.md](PROTOCOL.md) and [lock.json](lock.json) for the design saved before this experiment. The labels are read for membership and evaluation. The predictors receive only incoming unlabelled features and frozen logits.

## Compared predictors

The vote uses up to 16 preceding frozen native winners. T3A-P uses a prequential variant of Test-Time Templates Adjuster. Starting from the 1,000 classifier weight vectors, compute a native pseudo-label and entropy for each. Keep the 20 lowest-entropy supports per class. Normalize the supports, sum by pseudo-class and normalize the resulting templates. Score the incoming feature against these templates, then add that feature using the original classifier's pseudo-label and entropy. A route applies these alternative predictions only if the current input's frozen top-two gap meets the fixed cutoff. Returning frozen scores elsewhere preserves the native prediction. Updating the support history for all inputs keeps the underlying predictor identical across gates. The T3A predictor changes feature-dependent class scores and is covered by this output-routing argument. Its parameter trajectory has no shared additive-bias constraint.

In the original authors' implementation the arriving batch is appended before it is scored. We also evaluate this update-first convention with a single incoming frame as a secondary target-only diagnostic. Exact entropy ties retain earlier arrivals. We use double precision for support ranking, normalization and scoring after FP32 feature extraction. The linear warm supports include the original head bias only when generating native pseudo-labels. The template score itself has no intercept. [Original paper](https://proceedings.neurips.cc/paper_files/paper/2021/hash/1415fe9fea0fa1e45dddcff5682239a0-Abstract.html) · [Official implementation, pinned revision](https://github.com/matsuolab/T3A/blob/ff8cde5f06f61035c957720c6275c33893e0f564/domainbed/adapt_algorithms.py)

ResNet-18 IMAGENET1K_V1 uses the pre-existing vote strength and both cutoff values. ResNet-50 IMAGENET1K_V2 uses the same 4,000 ImageNet calibration IDs (including repeated draws), 200 anchor IDs, tolerance rank 178 and interpolated empirical 5th percentile. Its fitted cutoffs are 0.2936234474 and 0.3447582006. Its unrestricted vote strength is 3.44779682. The 18- and 50-layer models also differ in training recipe and default resize (256 vs 232 before a 224-pixel center crop). A comparison across them cannot isolate architecture depth.

## Reading the outputs

[generated/rows.tex](generated/rows.tex) has nine columns in order: backbone, predictor, frozen native accuracy, full accuracy, full source-ever, tolerance accuracy, tolerance source-ever, empirical accuracy, empirical source-ever. Accuracy is pooled over all target frames (percent); source-ever is an unweighted average over recording-specific unions on the same 2,000 training-audit draws (percent). Frozen source-ever is zero. Two routes with the same predictor and backbone share its entire support/history trajectory. A 5% theoretical exposure bound with 95% confidence applies on the declared training-file law for the tolerance-routed predictor with a prespecified frozen score. The unrestricted and empirical comparators have no assigned source bound. The validation bank has different membership and distribution.

[Per-recording counts](generated/per_recording.csv) give corrected and spoiled target frames, total correct and actual native monitor changes. [Summary](generated/summary.csv) gives full and routed accuracies, actual mean and maximum monitor fractions and counts above 5% for both source and validation. [Paired differences](generated/paired.csv) include recording wins/ties/losses and percentile intervals from 10,000 resamples of whole objects with all views. [Timing](generated/timing_pairs.csv) counts the frames affected by moving the update before prediction. All 1,091 RN18 and 1,305 RN50 differences switched back to the native frozen prediction. The update-first timing added 91 correct decisions but spoiled 163 on RN18; it added 160 but spoiled 227 on RN50.

The [diagnostic figure](generated/predictor_comparison.pdf) draws the unrestricted source trajectory and the target effects of warm-only, prequential, same-frame and voting predictors. The left axis places the warm state, post-update checkpoints and final used state on a categorical grid. The 150 recordings span 34–60 frames. Error bars in both panels are descriptive 95% object-cluster percentile intervals conditional on this corpus and shared source bank. The result archive preserves all stage counts and each first update's pseudoclass. On RN18 the first admitted support shifts its pseudoclass's mean share of the 2,000 source predictions from 0.086% to 32.521%. All the newly changed source winners at this step moved into that pseudoclass. On RN50 the corresponding shares are 0.085% and 0.257%. T3A warm-only source mismatch before seeing any target input is 170/2,000 for RN18 and 56/2,000 for RN50. The checkpoint diagnostic was requested after inspecting the main results.

## Regeneration and raw-image replay

From the PAA revision root, regenerate the table, numerical comparisons and vector figure on a CPU without original pixels. These commands read only the saved prediction CSVs, packed source-union masks and diagnostic records. Use Python 3.11+ with NumPy and Matplotlib.

```sh
python predictor_study/summarize.py --out rebuilt/predictor
python predictor_study/plot_predictors.py --out rebuilt/predictor
```

To repeat the experiment from authorised images, supply the original Washington RGB-D evaluation ZIP and local ILSVRC2012 train/ and val/ synset directories. The shared split lists are in transfer/locked and evidence/from_pixels/iteration/imagenet. Model weights come from torchvision. The encoding stage writes large private features into the specified scratch cache. The public records contain numerical results, source hashes and scientific identifiers. They contain no source/target pixel archive or model checkpoint. The original environment was PyTorch 2.7.1+cu128, torchvision 0.22.1+cu128, NumPy 2.5.5 and Python 3.12; Pillow and threadpoolctl are also needed. The verifier defaults to CUDA. [Washington data access](https://rgbd-dataset.cs.washington.edu/dataset.html) · [ImageNet access](https://www.image-net.org/download.php)

```sh
python predictor_study/encode.py --archive YOUR_WASHINGTON_ZIP --imagenet YOUR_ILSVRC2012 --cache YOUR_FEATURE_CACHE --output rebuilt/records
python predictor_study/replay.py --cache YOUR_FEATURE_CACHE --out rebuilt/records
python predictor_study/check_inputs.py --cache YOUR_FEATURE_CACHE --imagenet YOUR_ILSVRC2012 --out rebuilt/records
python predictor_study/diagnose.py --cache YOUR_FEATURE_CACHE --records rebuilt/records
python predictor_study/summarize.py --records rebuilt/records --out rebuilt/predictor
python predictor_study/verify.py --cache YOUR_FEATURE_CACHE --records rebuilt/records --report rebuilt/predictor/verification.json
python predictor_study/plot_predictors.py --records rebuilt/records --out rebuilt/predictor
```

The [source pixel hashes](records/source_pixels.csv) cover 8,200 accesses to 8,186 distinct existing image files. Both new feature reconstructions are finite with nonzero source feature norms. On RN18, source logits re-encoded on these local images had 4/2,000 source native winners and 0/2,000 validation native winners differing from the historical cached features. Across the respective banks, 417 and 166 images had at least one logit difference above 0.1; the earlier cache lacks source-image byte digests that could resolve the cause. The old tolerance cutoff of 0.14770794 was strictly below the independently re-encoded 178th order statistic of 0.14824104. The empirical threshold remained the archived value. This study consistently uses the new source monitors for both predictors and heads. All RN18 target predictions for frozen, unrestricted vote, tolerance vote and empirical vote matched the earlier Washington records. [Input audit](records/input_audit.json)

The independent verifier rebuilds each class template from the complete warm and preceding frame supports, sorts by entropy afresh and applies the actual state to all native monitor scores in all 1,000 classes. It checks all saved target outputs and all 4,800 complete source masks, including the warm state and the final actually used predictor state. The two independent full-predictor checks together cover 106,304,000 source image/state/predictor comparisons. [Verification report](generated/verification.json)

## Budget and independent-bank sensitivity

Run `python predictor_study/budgets.py --out rebuilt/predictor` to reproduce the 1%, 2%, 5% and 10% threshold refits from the released selector scores, target outputs and complete history masks. The [analysis specification](PROTOCOL_budgets.md) distinguishes the archived cutoffs and the fresh calibration of both rules on the re-encoded bank. The code also reconstructs exact binomial exposure limits for the two fixed original Washington margin selectors on their separate primary source audit bank.
