# Post-hoc analyses of the archived recognition streams

Run the following commands from the revision root using Python 3.11 or later and NumPy. They rebuild the CSV reports into `response_analysis/generated`. Each script accepts `--out PATH` for a separate output directory.

```sh
python response_analysis/washington.py
python response_analysis/boundaries.py
python response_analysis/matched_horizons.py
```

## Washington

`washington.py` reads the locked per-frame target predictions and labels, per-view packed source-change masks, and per-probe eligibility in `transfer/records`. It verifies target identity and probe order against the locked manifests. The primary probes are ImageNet training draw positions. Validation probes are the fixed subset of ImageNet validation images.

- `washington_correctness.csv` gives category and pooled native top-one counts. “Fixed” means a frozen error became correct. “Spoiled” means a previously correct prediction became wrong. The final four columns partition every target arrival according to correctness of the margin and maximum-softmax routes.
- `washington_monitors.csv` gives the number of eligible probes, the union of probes that ever changed over all 150 reset histories, the equal-view mean ever-change rate and largest view-specific rate. Each union is taken over the same 2,000 monitor positions. For unrestricted predictors all positions may receive alternative scores. For the capped vote the eligible count is its geometric possible-change set. The validation set measures distribution transfer. The script checks the observed rates, target accuracy, eligibility counts and unions against the archived Washington summaries.
- `washington_paired.csv` reports paired differences in percentage points. A replicate samples 50 physical object IDs with replacement and keeps all three elevations per sampled object. One set of 10,000 paired draws (NumPy generator seed 4517) gives two-sided percentile intervals. Each replicate divides the summed correct-target difference by its total target frame count or the summed changed-probe difference by its total number of view–probe pairs. The monitor positions and fitted cutoffs stay fixed. Eligibility and the union over the 150 observed histories are reported as census counts. The direct score comparison is retrospective.

## Development-stream boundaries

`boundaries.py` reads the compact per-arrival records under `records`. These retain the original stream order, recording ID, frame index, accepted target label bitmask, and each named method's actual prediction. Vid-Robust recording integers index the zero-based lines of `vid_recordings.txt`. The optional importer `python response_analysis/import_continuous.py PATH/TO/iteration` recreates the records from the historical checkout. Its SHA-256 inventory identifies the input files used. The standard rerun uses the bundled records.

Following the published continuous protocol, only the start of a new stream clears the history. We locate a switch at each change in CORe50 object ID within a session or Vid-Robust neighbourhood ID within a shuffled order. A new neighbourhood can share a category with its predecessor. Time within the recording counts observed arrivals, beginning with one. Each arrival belongs to one of three disjoint groups.

- `initial_1_to_16` comprises arrivals 1–16 of the first recording of a stream. Its history starts empty.
- `switch_1_to_16` comprises the first 16 available arrivals of every later recording. The actual history carries across the switch. Shorter recordings contribute their available arrivals.
- `arrival_17_plus` comprises all remaining arrivals, including those from the first recording. At this point the preceding 16 observations all belong to the current recording.

`boundary_by_stream.csv` contains the counts for each session or shuffle. `boundary_pooled.csv` sums their numerators and denominators. Counts include each of the three original Vid-Robust ordering passes over the same 22,179 frames. In both outputs, `recording_passes` counts contributing recordings in that stratum across the evaluated passes. Per-arrival correctness uses the 50-way object index on CORe50. On Vid-Robust, restricted top-one accepts any annotated category among the 30 classes and native top-one maps the native winner to the same labels, treating a winner outside the mapping as incorrect. All fixes and spoils compare a method with freezing at the same arrival. The program verifies the complete-stream count or accuracy of every policy against numerical summaries in `evidence/raw` and checks the full-vote CORe50 stratum totals against the original session reports.

## Matched-horizon source disagreement and target eligibility

`matched_full_vote_unions.csv` compares the union of changed monitor positions under the full vote for the same list of target arrivals under two history policies. For reset histories it takes the bitwise union over all 50 individual clips within each CORe50 session, or over all 1,109 Vid-Robust neighbourhoods. It preserves each original cold start. For continuous histories it reads the single recorded session or shuffled-order union with history carried across clip boundaries. Distinct probe positions contribute once to each union. The reset union uses the identical set of isolated histories for each Vid-Robust order. `both`, `reset_only` and `continuous_only` report the mask intersection and directional differences. `reset_mean_recording_pct` separately describes a single average recording.

The reset masks come from `experiments/results`; their row counts are checked against each recording's stored count. The compact `records/continuous_full_vote_masks.npz` extract preserves the same monitor order. To reproduce this extract from the original checkout, run `python response_analysis/matched_horizons.py --iteration PATH/TO/iteration` with SciPy and threadpoolctl installed. The importer reads the archived continuous full-vote masks for CORe50 session 11 and both ImageNet banks. For CORe50 session 9, it applies the evaluation code's exact vote-union calculation to the original stored full-vote histograms and frozen source logits. It repeats that calculation on session 11 and checks all corresponding archived mask bits. The import writes its input SHA-256 inventory. All reported historical continuous percentages are checked against their original numeric results when available.

`washington_target_eligibility.csv` uses each follow-up encoder's 6,644 recorded native top-two gaps and its locked tolerance and empirical cutoffs. The script verifies every resulting flag against `predictor_study/records/*_predictions.csv` and checks every frame identity against the locked target manifest. It reconstructs both ResNet-18 routed votes and compares every prediction to the primary Washington evaluation. These target admission fractions indicate where the alternative predictor may act. A routed frame may retain the frozen winner.
