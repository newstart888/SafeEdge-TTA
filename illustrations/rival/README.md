# First reachable rival in the CORe50 appearance box

## Suggested figure caption

**A third-ranked class can reach the frozen winner before the runner-up.** (a) For object 45, frame 20 of CORe50 session 9, each line gives the smallest attainable logit gap between frozen winner 28 and the indicated rival over an appearance box of radius ρ. Class 16 starts farther behind than class 36, but its gap decreases faster. The respective ties occur at 0.0548 and 0.1268. Each line minimizes over all allowed states for its own rival. (b) Eight of the 608 frames exposed at the runner-up-derived cutoff would be missed by scoring the runner-up alone. Each row shows the earliest tie across all rivals and the tie with the frozen runner-up. The two panels share a linear radius axis from 0 to 0.14. The dotted vertical line in (b) marks the runner-up-derived cutoff of 0.05824448. Panel (a) uses the row with the largest difference between the two radii.

## Reproduce

Run `python illustrations/rival/draw.py` from the release root. Use `--output DIR` to regenerate into a separate directory. NumPy, SciPy and Matplotlib suffice. The 165 × 72 mm full-width plate is supplied as vector PDF, SVG with editable text, EPS and a 300-dpi PNG preview.

[Representative frame, census and input digests](geometry.json) · [All eight frames and their line coefficients](missed_frames.csv)

The source inputs contain the stored 14,994 × 50 frozen logits and eight-coordinate box geometry, original ordered session-9 object/frame IDs, and the 4,000 prespecified calibration draws with replacement. `draw.py` re-evaluates every winner–rival support and ratio, checks every all-rival score against the archival array and recalibrates the runner-only cutoff at the inward-rounded 178th sample score. This shortcut marks 600 inputs while the all-rival census marks 608 at that same radius. Over the full pool a rival below the frozen runner-up gives a strictly smaller radius for 6,730 inputs. These are continuous-box exposure counts.

Among the eight missed inputs, choose the one with the largest runner-up tie radius minus its all-rival tie radius. Break a selection tie by source pool position. The chosen native object classes use one-based IDs. The stored frame and object IDs are printed directly, and the stored source-array position is zero-based. On the selected frame the two plotted equations in native logit units are:

```text
class 16, frozen rank 3   0.00744500275167 − 0.13593125905624 × ρ
class 36, frozen rank 2   0.00481958313043 − 0.03801500798720 × ρ
```

The plotted vertical units are thousandths of a logit. Negative margins indicate a state where the rival can outrank the original winner. The coordinates follow from exact linear minimization over each scaled continuous box. They describe attainable states, independently of which states the empirical controller later visits.
