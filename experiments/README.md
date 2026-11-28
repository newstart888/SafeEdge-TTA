# Replaying the two historical video benchmarks one recording at a time

The new comparison starts the policy with empty history at each released recording ID. It then replays that recording in chronological order. This changes what histories are available to the policy, particularly on the short ImageNet neighborhoods. No threshold, history length, weight or amplitude is reselected when a recording is held out. Since no target training is required, leaving the other target recordings out of parameter fitting gives the same frozen policy in every fold. This is a retrospective assessment on recordings already examined in earlier work.

## Inventory and input rights

[split.csv](split.csv) enumerates all 550 CORe50 session–object pairs and all 1,109 distinct released VID neighborhood directory IDs. It includes full frame ranges, counts, former source roles, historical result exposure and membership in the early 314-video VID prefix. The manifest uses the full CORe50 RGB archive for recording counts, including source recordings subsequently subsampled by the historical feature extractor. Exact historical CORe50 roles are as follows.

| Sessions | Historical role |
|---|---|
| 1, 2, 4, 5 | Supervised source head fitting from every fifth frame |
| 6 | Paired appearance perturbations used to derive the low-rank shape |
| 8 | Four uniformly spaced anchor frames per object for the median vote strength. A separate full-session replay also served historical comparator selection |
| 9 | Population for uniform-with-replacement calibration; historical source envelope census |
| 11 | Separate recordings for transfer monitoring, historically analyzed |
| 3, 7, 10 | Target results examined in several earlier policy comparisons; all 150 recordings now replayed independently |

The protected ImageNet pool contains 1,262,967 training filenames after removal of historical fit, basis and anchor files. [The frozen manifest](../evidence/from_pixels/iteration/imagenet/manifest.json) records the calibration draws, and [the independent draw list](../evidence/from_pixels/iteration/imagenet/train_audit_ids.json) records 50,000 with-replacement monitor draws. The audit has 49,020 unique files. Its independent draw includes 143 instances of filenames also sampled for calibration. All 50,000 clean validation images form a second, disjoint transfer bank. Neither bank receives target frames. All labeled VID neighborhoods were in earlier result tables. The released metadata identify individual neighborhoods by directory, and do not supply a further provenance grouping above those IDs. The group-level intervals condition on this choice. Keep the exposure budget tied to a native ImageNet image; the benchmark's 30-class restricted frame scoring is separate.

Download source pixels and annotations from their owners under the applicable terms. The original CORe50 RGB archive is available through the [CORe50 project](https://vlomonaco.github.io/core50/). Obtain the 2012 training and validation images via [ImageNet](https://www.image-net.org/download.php). Use the authors' mapping, frame annotations and JPEG release for [ImageNet-Vid-Robust](https://modestyachts.github.io/natural-perturbations-website/). The [from-pixels reproduction guide](../evidence/README.md#access-splits-and-re-encoding) builds the required feature tree from licensed archives in a standalone checkout. The recording experiment outputs in this directory contain derived predictions, correctness indicators, packed change masks and IDs.

## Reproduction

The saved [lock](LOCK.json) covers the pre-analysis plan, role manifest, fixed thresholds and source inputs. It was created once before this recording-reset experiment. Its SHA-256 is `e4ece951562a4241c2237e71e6a0fa0d7c1dacc72b57018dd667ffccee998d15`. Recorded filenames under original_inputs are relative to the historical iteration directory. Keep the original lock, plan and manifests byte-for-byte, including line endings. No third-party time registration is claimed.

Run from the experiments directory in an environment with Python, NumPy, SciPy and threadpoolctl. The archived replay used Python 3.12.7 and NumPy 2.5.5. CPU evaluation was sufficient. The table can be regenerated using just the two small compressed raw records, Python, NumPy and SciPy.

```sh
python summarize.py --raw results --output rebuilt_summary
python replay.py --iteration ../../iteration --output rerun
python verify.py --iteration ../../iteration --raw rerun --report rerun/verification.json
python summarize.py --raw rerun --output rerun/summary
```

`replay.py` verifies original cache hashes by default. For a separate reconstruction of the same input trees from licensed pixels use the explicit flag `--reencoded-inputs` and a fresh output directory. That mode retains the frozen local protocol and parameter hashes. For ImageNet it also verifies the original target filename/pixel digests, label dictionaries, source-file IDs and monitor IDs by hash. It checks recording IDs, counts and frame limits, and verifies recomputed source parameters within numerical tolerances. Pass the same flag to `verify.py`; it independently checks that the actual certified threshold is strictly below the appropriate recomputed order statistic. Differences from the archived source parameters or input dimensions that fail these checks require investigation. Compare fresh reconstruction results to the archive under their own provenance. A word-size, BLAS or feature-encoder change can move boundary cases. The archived historical thresholds were used exactly. On this replay, 199 CORe50 calibration draws satisfied the empirical threshold, compared with 202 under the historical floating-point evaluation. The saved unrounded values and recomputed values are in parameters.json and the run records.

For a standalone revision without the historical checkout, first use ../evidence/prepare_inputs.py with your authorised images as described in the from-pixels guide, then run the following commands from experiments, substituting the scratch build directory for YOUR_BUILD. The earlier commands with ../../iteration use the original research checkout.

```sh
python replay.py --iteration YOUR_BUILD/iteration --reencoded-inputs --output rebuilt_features_run
python verify.py --iteration YOUR_BUILD/iteration --reencoded-inputs --raw rebuilt_features_run --report rebuilt_features_run/verification.json
python summarize.py --raw rebuilt_features_run --output rebuilt_features_run/summary
```

The raw files contain an ordered recording array, frame indices and offsets into each target prediction/correctness array. Each source bank supplies one eligibility bit vector per gate and one full-vote and full-mean union bit vector per recording. The routed union equals the intersection of the corresponding full-policy union and the frozen eligibility vector. `summarize.py` reconstructs all 17,626 recording-by-method-by-bank rows from these data and cross-checks the plain CSV records when present. `verify.py` rebuilds all 470,057 target decisions from frozen features and applies every published state to a deterministic mixture of eligible, changed, unchanged and uniformly sampled source rows. The saved report covers 176,950 sampled monitor-row trajectories across both datasets.

## Interpreting outputs

* [Per-recording output](summary/per_recording.csv) includes recognition, exact native-winner change counts, denominators and protected-population bounds. An empty source_bound_pct means no certified upper bound was assigned to the method. 0 for the frozen policy is deterministic; 5 for each certified route carries its specified 95% confidence on the declared source population.
* [Summary](summary/summary.csv) pools target frames and averages realized monitor percentages with equal recording weight. Minima and maxima show the variation across trajectories. above_5 is the number of recordings for which **actual monitor changes** strictly exceeded 5%. It never counts eligible source samples as actual changes. [Paired differences](summary/paired.csv) resample 50 recurring CORe50 object identities with their three sessions or 1,109 released VID IDs. [Ready-to-typeset rows](summary/reset_rows.tex) use the transfer bank for both benchmarks.
* Both fixed margin selectors had zero transfer-monitor exceedances in 150 CORe50 and 1,109 VID recordings. Under exchangeable independent clusters conditional on this fixed monitor and setup, the two-sided exact binomial upper references for at least one exceedance in a cluster are 7.11% for a three-session CORe50 object and 0.332% for a VID ID. These are assumptions for an illustrative reference, distinct from the calibration confidence. At the two historical margin thresholds the population frame envelope was 624/14,994 vs 711/14,994 on CORe50, and the independent ImageNet source draw gave 2,043/50,000 vs 2,238/50,000 eligible native inputs.
* The full-vote unions on short independently started VID neighborhoods were small even without a gate. They concern only those histories used in a single 1–21-frame neighborhood. The original three long concatenated orders and the reset runs answer different operational questions. With the identical calibrated margin selector, routing a logit mean instead of a vote raised mean validation-monitor ever-change to 5.402%, including 1,106/1,109 recordings over 5%. The validation images are outside the declared training-file population.
