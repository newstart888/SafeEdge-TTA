# Checking the rival geometry and finite-population calibration

Run `python geometry_audit/verify.py` from the release root with NumPy and SciPy. The script reads the included derived scores and archived calibration trials, then prints the fields in `results.json`. Add `--output PATH` to save the report elsewhere. The appearance comparison was added after review. Both policies use the same original CORe50 session-9 calibration draw.

## Results

| Score calibrated on 4,000 draws | Continuous box radius | Frames marked by score | Frames exposed under all rivals | Exposed frames missed |
|---|---:|---:|---:|---:|
| All rivals | 0.05594234 | 586 | 586 | 0 |
| Frozen runner-up alone | 0.05824448 | 600 | 608 | 8 |

A rival below the frozen runner-up has a strictly smaller critical radius on 6,730 of the 14,994 frames. The two cutoffs both yield less than 5% actual exposure on this finite pool. Eight inputs at the shortcut radius demonstrate the defect in using the runner-up to certify the complement.

| Source unit for voting margin | Calibration draws | Tolerance rank | Safe single draws / population | Exact probability of exceeding 5% | Simulation exceedances |
|---|---:|---:|---:|---:|---:|
| Frame | 4,000 | 178 | 750 / 14,994 | 4.87234% | 487 / 10,000 |
| Aligned 20-frame segment | 200 | 5 | 38 / 746 | 2.32698% | 233 / 10,000 |

For a pool of size N sorted in increasing order, let u be the score at one-based rank floor(N/20) + 1. A cutoff exposes more than 5% of the pool exactly when it is at least u. Apply the implementation's monotone inward rounding to every individual score. Call a draw safe if its rounded score is strictly below u and let p be the resulting pool fraction. The kth rounded sample score is at least u exactly when at most k − 1 of the n sampled scores are safe. Its probability is the binomial CDF at k − 1 for n independent draws with success probability p. This accounts for score ties and the actual floating-point cutoff on these positive finite populations. The verifier independently recounts every tolerance bank in the archived simulation.

## Inputs and reconstruction

The only additional binary input, `inputs.npz`, contains the 14,994 × 50 float64 frozen source logits, the 8 × 50 score displacement matrix B and the 4 × 8 mean projected perturbations. The bounds for each coordinate are the smallest and largest observed mean displacement extended to include zero. For every frame `verify.py` evaluates the score gap divided by positive box support over every rival. It separately evaluates the same ratio for the frozen runner-up. Stable class order breaks ties. Across session 9, the recomputed full scores differ from the archived scores by at most 2.10 × 10⁻¹⁵, and the native top-two gaps differ by at most 1.67 × 10⁻¹⁶.

To rebuild the small input after reconstructing the licensed CORe50 feature tree, run `python geometry_audit/extract.py PATH/TO/iteration/video OUTPUT.npz`, then `python geometry_audit/verify.py --input OUTPUT.npz`. The extractor multiplies the session-9 frozen features by the archived ridge head and adds its intercept. The evidence reconstruction guide describes the pixel-to-feature steps.

| Source or output | SHA-256 of archived input or supplied extract |
|---|---|
| Historical `iteration/video/source_model.npz` | `b5f59d6adc9b73871902e3601d82e6819f1015cf17ad433f53b2459d95d3afc9` |
| Historical `iteration/video/cache/session9.npz` | `3a27dcdeb5c4871a5b8cc450523eb14f8012fde32162882ec4ed95406b40884c` |
| Released `geometry_audit/inputs.npz` | `4b4cc4066eadd57623dc3d96126f687556b1262c53b02bc886abaf0622b8fb98` |
| Released `evidence/raw/geometry_and_ids.npz` | `4efb39633762362c9651abb320505973aad542f0289afe7cf832b66acfe81824` |
| Released `evidence/raw/box_traces.npz` | `d0458f7549fea9e1f5a8f629de02b67a971528038a7d4a895e669ef2e309fce7` |
| Released `evidence/raw/recalibration_trials.csv` | `2b8823f3e20d73c842e286d13cb0df48af747d995cf49b95be4400b896130bc0` |

## Trace from source fit to published appearance state

1. **Fit on source features.** The function `head_geometry` in [video/evaluate.py](../evidence/from_pixels/iteration/video/evaluate.py) fits the ridge classifier W with intercept on labeled source features. Let μ be the training feature mean, C an orthonormal basis of centered class means and U the eight leading directions of source perturbation differences. The projection uses D = U − C(CᵀU) and A = D(DᵀD)⁻¹, giving AᵀU = I. The correction map is B = UᵀW. The columns of A extract update coordinates from centered features.
2. **Score the current batch.** The `main` function of the same file applies the previously published integer state q to every input in a batch. The logit vector is ℓ(x) − Bᵀq/4096. The initial q is zero. A short final batch uses the last published state.
3. **Obtain the proposal and audit input.** For each complete 64-frame target batch, compute the mean of Aᵀ(z − μ) on its first 32 features and independently on its last 32. The quantizer multiplies each mean by 4096, rounds to nearest integer with ties to even and saturates to [−32768, 32767]. The resulting vectors are f for fitting and h for auditing.
4. **Choose the next state.** In `replay`, form q′ by rounding (q + f)/2 to nearest with ties to even, then clipping coordinatewise to the calibrated integer box. Given original shape bounds l and u, the integer lower and upper limits are ceil(4096ρl) and floor(4096ρu) intersected with the signed 16-bit range. The bounds are constructed in [certificate/core.py](../evidence/from_pixels/iteration/certificate/core.py). Choose the entry r with smallest squared Euclidean distance to h from the ordered candidates (q, 0, q′). An exact tie chooses the first. This state serves the next batch. Target labels enter only the subsequent accuracy scoring. Both frame- and segment-calibrated box policies use this same update, as seen in [shots/segment_eval.py](../evidence/from_pixels/iteration/video/shots/segment_eval.py).
