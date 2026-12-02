# Stream motivation and calibration figures

From the revision root, run the following command with NumPy and Matplotlib installed. It produces the three vector PDFs, EPS files and PNG previews.

```bash
python illustrations/draw.py --out reproduced-illustrations
```

The script reads `raw/trajectory.npz` and `raw/policy_examples.json`. The first archive contains monitor frame IDs, a Boolean matrix of pointwise disagreement and the all-monitor time series. The JSON stores the lower tolerance ranks, independently calibrated radii, signed integer proposal/bounds and example frozen/full-vote/routed predictions. All source data here are numerical outputs. To recreate them from the original project with its CORe50 feature caches, use `python illustrations/collect.py /path/to/SafeEdge-TTA` with threadpoolctl available.

## Stream motivation

The stepwise anchor gate adapts over CORe50 target session 3. At each publication, score the same 14,991 session-11 monitor frames with the new state and compare against the frozen winner. Panel a shows the first monitored object in release order, using all 300 of its consecutive frames. Each coloured cell is centred on the integer update index and source frame ID where disagreement was measured. The two panels share the horizontal range, and the aggregate percentages are drawn as steps at the recorded update indices. Panel b counts all 50 monitored objects. Update 234 disagrees on 1,039/14,991 (6.93%) frames; 2,414/14,991 (16.10%) have differed at least once up to that point. No calibration confidence or target accuracy is encoded in either trace. The stepwise gate checks at most 10 changes among 200 source anchors per candidate.

The collector uses `iteration/video/target_session3.npz`, the frozen score map `source_model.npz` and the session-11 feature cache. It verifies the final packed mask and every time step against `iteration/video/figure_data/session3_retention.csv`. The plotted curves include the initial state before any update.

## Calibration policies

The upper panel uses the same source sampling unit for the two policies in each row. A frame-calibrated appearance box limits state magnitudes in eight coordinates. The vote router compares a native logit gap against its own cutoff. The two numbers live on different scales. The frame and segment banks are the historical draws from CORe50 session 9, sampled with replacement. The one-second score is the minimum of 20 successive first-flip scores.

Both lower panels use frame calibration in CORe50 target session 3. Panel b shows the first 64-frame batch. The first 32 frame projections provide the fit, the candidate is the rounded midpoint, and the held-out half scores hold, zero and the bounded candidate. State coordinates one and four move from (-120, 37) to (-53, 25) in integer units of 1/4096. The displayed rectangle is the exact projection of the full eight-dimensional box. Panel c plots the frozen logit gaps of two frames of target object 1. The same 16-frame-history vote would return object 1 at frames 129 and 170. The router returns the frozen object 2 at frame 129 (gap 0.004605) and changes object 40 to object 1 at frame 170 (gap 0.001569). The cutoff is 0.004177 in native logit units. Ground truth is used only in the explanation.

The collector verifies the clipped state against `box_states[1]` in the original target-session archive and both routed examples against `iteration/temporal/routing/predictions.npz`. It independently reconstructs the relevant vote histograms using the preceding frozen winners. Numeric object IDs in the figure use the CORe50 release's one-based numbering.

## Export checks

Both PDFs contain editable text and vector paths. Their PNG previews and separate renderings of the exported PDFs were inspected. Both EPS files were additionally converted with epstopdf and visually checked. Data sources and exact values can be inspected without access to the original benchmark images.


## Frame scores, calibration ranks and online decisions (Fig. 2)

Run `python illustrations/draw.py --out reproduced-illustrations` for all figures or `python illustrations/scripts/framework.py --out reproduced-illustrations` for this plate. It uses NumPy, Matplotlib and Pillow. At its native 165 mm width the figure uses 8.0–9.5 pt type. The PDF retains vector axes, traces, text, markers and state paths. Each embedded photograph is an original 350 × 350 camera frame. Its outline marks the 128 × 128 benchmark crop. At the manuscript width of 174 mm, each photograph spans about 14.1 mm.

- **Source segment.** In CORe50 session 9, aligned segment 648 (zero-based) contains object 44 at frames 103–122. Panel a plots every first-tie radius from `frames/cup_trace.csv`. Its minimum occurs at F112 (0.00263011004102138). Source images at F103, F112 and F122 are centred on the corresponding frame IDs of the plot. The logarithmic vertical axis resolves the positive minimum and the large peak within the same segment. This segment attains the fifth order statistic among the historical 200 sampled box scores. The inward-rounded cutoff falls strictly below that boundary value.
- **Calibration ranks.** Panel b displays the lowest 12 ranks of the 200 calibration draws, as discrete points, with ties repeated according to `draw_count_le` in `frames/calibration_ecdf.csv`. Only the first-tie example in panel a supplies the marked box statistic. The gap statistic uses the fifth-ranked segment under a separate scoring rule. The deployed box radius is 0.0026301100410192372 and the deployed vote cutoff is 0.0001816515253413435. Equal-looking rounded values in the plot show the location of the rank, while the stored cutoffs retain the strict inward convention.
- **Appearance state.** Panel c uses the first nine rows of `../evidence/raw/box_traces.npz::s3_segment_states`, comprising the initial state and eight successive publications in session 3. Two displayed integer coordinates follow (0,0), (−2,1), (−2,1), (−2,0), (−2,0), (−2,−1), (−2,−1), (−2,−1), (0,0). The two plotted coordinates use equal physical scales. Each unit is 1/4,096. The annotations give all update indices at each state, including the visit to the origin at updates 0 and 8. The full integer box is bounded below by (−2,−1,0,0,0,0,0,0) and above by (0,1,1,1,0,0,0,0). These bounds were independently checked by multiplying the coordinatewise extrema of the four original source shifts (extended to include zero) by the calibrated radius and 4,096, then rounding both boundaries inward, using `iteration/video/source_model.npz::shifts` in the historical project. Each published state is first used on the following batch.
- **Temporal vote.** F267 of session 3, object 1, is the first correction by the segment-calibrated vote in that session. Target measurements are in `frames/target_decisions.csv`. The native gap is 0.0000416197058663. The chronological history from `../experiments/results/core_raw.npz::frozen_native` contains 14 predictions for object 1 and one each for objects 26 and 19. Only the 16 preceding winners vote. Native class 4 changes to class 1. The current frozen winner is appended after the decision. Object IDs are one-based.

The benchmark crop and camera-frame paths and SHA-256 digests are recorded in `frames/manifest.csv` and `frames/full_size_manifest.csv`. Photographs are reproduced at reduced display size. CORe50 is credited to Vincenzo Lomonaco and Davide Maltoni. [Dataset and attribution](https://vlomonaco.github.io/core50/) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

Panel (d) places one frozen class on the categorical vertical axis at each frame ID from 251 to 266 of the target recording. Frame 256 contributed class 26 and frame 257 class 19; the remaining 14 supported class 1.

**Suggested caption.** Frame scores and segment calibration on CORe50. (a) Frame 112 has the smallest first-tie radius in this one-second source segment. (b) The two marked fifth order statistics from 200 segment draws set separate cutoffs just below the marked values. (c) The first eight published appearance updates stay inside the projected integer box. Each state first applies to the following batch. (d) Frame 267 falls below the vote cutoff. Fourteen of 16 earlier frozen winners favour object 1, changing class 4 to class 1. CORe50 frames by Vincenzo Lomonaco and Davide Maltoni [10], shown at reduced size under CC BY 4.0.

## Figure typography and plot frames

All eight figures load the [common Matplotlib style](../figure_style.mplstyle). The published artwork was generated with the installed Times New Roman typeface, including upright and bold text and the Greek symbols used in the diagrams. To match the published typography, install a licensed copy of Times New Roman before running the figure scripts. Matplotlib uses Liberation Serif or DejaVu Serif on machines without Times New Roman. This changes glyph shapes and file hashes. Numerical inputs, plotted values and statistics are independent of the choice of typeface. The plotting panels have four visible edges with tick labels on the left and bottom where needed.
