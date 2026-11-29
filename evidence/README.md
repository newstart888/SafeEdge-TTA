# Video results and reproducibility

## Rebuild the published numbers

Run these commands from the revision root in Python 3.11 or 3.12. The numerical path uses NumPy, SciPy and Matplotlib. The optional cache importer also uses threadpoolctl.

```bash
python -m pip install numpy scipy matplotlib threadpoolctl
python evidence/regenerate.py --out reproduced
python evidence/recalibrate.py --output repeated-calibration.csv
```

The first command-line program reads the recorded counts, predictions, states, masks and calibration trials in `evidence/raw/`. Its output includes the paper's historical video table, frame/segment comparison, calibration summary and editable PDF/SVG figure. The second program repeats the supplementary experiment from the saved frozen margins and segment membership. The two commands can run on a CPU without benchmark pixels, model weights or vendor tools. The original video-level tables pooled target frame counts and averaged the three monitor unions. The three ImageNet-Vid-Robust orders repeat the same frames. 

For a check that also compares byte-level output against the included files on the original numerical stack, run `python evidence/verify_clean.py`. The revision was checked with NumPy 2.5.5, SciPy 1.18.0 and Matplotlib 3.11.0. A different graphics stack may serialize an equivalent figure differently. The verifier accepts `--core-feature-cache PATH` to refit the appearance head, recalibrate, replay all three sessions and independently recompute the segment census. The stored verification report records matching predictions, published states, calibration draws and monitor masks. From the complete historical checkout, `python evidence/import_history.py /path/to/SafeEdge-TTA` refreshes the numerical extracts, also checking every saved appearance state against the original frozen features. The importer writes into the revision's raw record directory.

## What the records measure

| Numerical record | Unit and interpretation |
| --- | --- |
| `raw/box_traces.npz` | Saved per-session predictions, signed appearance states and packed source exposure/monitor disagreement masks. Unpack in big-endian bit order and trim padding to the frame count before indexing segments. |
| `raw/geometry_and_ids.npz` | Object and chronological frame indices for sessions 3, 7, 9, 10 and 11. Derived native gaps and per-frame continuous-box first-flip thresholds for source session 9 and transfer session 11. |
| `raw/box_envelopes.csv`, `raw/box_census.csv` | Possible change anywhere in the allowed continuous region. The independent monitor uses the same radii. A frame at equality is counted conservatively. |
| `generated/segment_outcomes.csv` | Correct, corrected and spoiled target predictions plus observed source changes during each published trajectory. For each source unit the monitor records one Boolean over time. |
| `generated/segment_source_data.csv` | Every complete source segment, its first and last frame, and the number of exposed frames under each box. It reconstructs both figure panels together with the frame census in the input envelopes. |
| `raw/control_*.csv`, `raw/routing_*.csv`, `raw/core_sessions.csv`, `raw/vid_orders.csv` | Historical long-stream comparisons. The primary target modes are CORe50 object identity and 30-class VID-restricted top-1. VID source changes always use the native 1,000-class winner. |
| `raw/recalibration_trials.csv` | The 40,000 paired-method rows come from 10,000 fresh banks for each of two units. The bank is the unit for the reported binomial Monte Carlo intervals. The original 5%/95% theorem concerns a single prespecified rule on its declared source population. |
| `raw/hardware_*.npz`, `raw/hardware_readbacks.csv` | Board outputs, integer reference, two paired CPU/NPU timing repetitions and 156 FPGA transactions. The median and 95th percentile are reconstructed directly from batch-level timings. |
| `raw/provenance.json` | Original relative file path and SHA-256 of each copied raw record. Regenerated quantities use the openly inspectable collecting script. |

The figure summarizes the CORe50 appearance box. A frame-calibrated and a segment-calibrated box both used the same head and shape. Session 9 has 14,994 frames, of which 14,920 lie in its 746 complete one-second segments. Start at the first available frame of each contiguous object recording, split at any gap or object change, then take disjoint runs of 20 frames and discard the final short run. The first panel counts segments for each number of exposed frames. The second gives frame exposure among all session-9 frames, including tails, and segment exposure among its complete segments. These percentages are population censuses. The target accuracy and correction counts are measured separately on sessions 3, 7 and 10. The segment demonstration using a routed vote is a second experiment with a different frozen score statistic.

## Replaying the appearance update

The [CORe50 feature and controller code](from_pixels/iteration/video/evaluate.py) estimates eight appearance directions on source perturbations. For the shift estimate it removes the component of each direction along the centred source class means and checks that the remaining directions have full column rank. The classifier applies the estimated shift along the original eight directions. The lower and upper coordinate limits include zero. Their calibrated radius comes from either 4,000 frame draws (seed 184130) or 200 one-second draws (seed 94803).

The [one-second replay](from_pixels/iteration/video/shots/segment_eval.py) starts from zero and scores all 64 frames of a batch with its current state. It averages the projected shifts separately for each half of the batch, scales each mean by 4,096 and rounds to the nearest integer, with ties to even, in the signed 16-bit range. The proposed state lies halfway between the current state and the first mean. The controller rounds the proposal by the same rule and clips it to the calibrated intervals, whose endpoints are rounded inward. It chooses whichever of the current state, zero or the clipped proposal lies closest to the second mean in squared distance. Equal costs follow that same order. The chosen state takes effect on the next batch. A short final batch retains its current state.

## Access, splits and re-encoding

Obtain each benchmark under its distributor's terms. The package includes relative file identifiers, numerical outputs, selection code and splits. For CORe50 obtain the original cropped 128-by-128 RGB ZIP (published MD5 `745f3373fed08d69343f1058ee559e13`). For ImageNet obtain the ILSVRC2012 train and validation images arranged in `train/<synset>/` and `val/<synset>/` directories. For ImageNet-Vid-Robust use the authors' combined ImageNet-VID/YTBB archive with their frame labels, accepted sets and synset mapping. The historical record used a preserved copy of the authors' archive. Access to these image archives is required only for full re-encoding. [CORe50 authors' download page](https://vlomonaco.github.io/core50/) · [ImageNet data access](https://www.image-net.org/download.php) · [Video benchmark authors' download page](https://modestyachts.github.io/natural-perturbations-website/)

CORe50 head fitting uses every fifth frame of sessions 1, 2, 4 and 5. Session 6 supplies the eight-coordinate basis from paired source perturbations. Four evenly spaced session-8 frames per object supply 200 anchors. A separate full session-8 replay supports historical source matching. Session 9 supplies the finite source population. The original frame sample comprises 4,000 uniform draws with replacement (seed 184130), and the segment sample comprises 200 draws with replacement (seed 94803). Session 11 is a distinct recording condition reserved for transfer monitoring. In each of the three benchmark target sessions objects are concatenated in numeric order with the frozen-score history carried across recording boundaries. The revision's reset-at-recording results use their own protocol and split manifest under `experiments/`.

For ImageNet the fitted native head comes from torchvision ResNet-18 IMAGENET1K_V1. In each training synset, reserve 16 rows for the feature summary and two for paired interventions. Draw 200 anchors without replacement from the remaining files. The finite protected population contains 1,262,967 training files after excluding these. Draw 4,000 calibration IDs with replacement. The independent same-population monitor consists of 50,000 fresh training draws with replacement. A second monitor uses the 50,000 distinct validation images. The recognition target is all 1,109 manually reviewed VID neighborhoods, internally sorted by frame number and concatenated in three seeded shuffled orders (41, 42 and 43). The file `from_pixels/iteration/imagenet/manifest.json` lists calibration and fitting draws. `train_audit_ids.json` lists the independent training monitor. The early 314-neighborhood analysis is identified separately in the historical subset manifest. 

The authors’ original combined-archive S3 URL returned HTTP 403 in the access check. A publicly preserved copy of that URL returned a valid HTTP byte-range response. The full compressed archive is 3,158,810,719 bytes and its archived SHA-1 digest in Base32 is `J53QC5AGDH5Z4LJON4JS62VFJX3LQX2Q`. The historical extraction consumed only its first 55 verified chunks. The package records their offsets and SHA-256 digests in `from_pixels/iteration/imagenet/video_robust/archive_provenance.json`. [Preserved author archive](https://web.archive.org/web/20220707114905id_/https://do-imagenet-classifiers-generalize-across-time.s3-us-west-2.amazonaws.com/imagenet_vid_ytbb_robust.tar.gz)

A single full rerun uses the original code for the head, update, source monitor and causal history. The wrapper copies the code and manifests to a scratch tree and allocates all outputs there. The image selection, numerical controls and integer rounding match the archived scripts. The extractor reads a user-supplied local archive. Use Linux, Python 3.11+, a CUDA-enabled PyTorch/torchvision installation, NumPy, SciPy, Numba, pandas, Pillow and threadpoolctl. For example, compatible versions include torch 2.7.1 with torchvision 0.22.1 and NumPy 1.26.4 with Numba 0.60.0. Allow sufficient disk for local features. The hardware/BLAS/GPU stack can change low-order feature bits.

```bash
python evidence/prepare_inputs.py --work /scratch/paa-video --core-archive /data/core50_128x128.zip --imagenet-root /data/ILSVRC2012 --vid-archive /data/imagenet_vid_ytbb_robust.tar.gz
```

Use `--stages core` to rerun the CORe50 appearance-box study alone. The default executes `core imagenet vid compare` and produces the historical clip/session records and the shot-routed vote comparison. To resume a later stage, supply the same scratch path and its original input argument. Point the revision recording experiment at `/scratch/paa-video/iteration` to evaluate a fresh feature reconstruction. The numerical rerun from saved arrays and the complete CORe50 refit/replay from the archived features were exercised for this revision. Full image re-encoding remains an optional, hardware-dependent reproduction path.

## Deployment scope and hardware evidence

The host pipeline sends resident normalized tensors through the RK3588 NPU frozen ResNet-18. Its CPU normalizes pooled features, predicts classes and projects the two half-batches. The local CPU also updates the eight-coordinate state. The VU9P can implement the integer clipping, candidate scoring and atomic commit in place of the CPU update. The recorded hybrid path includes the SSH/JTAG bridge and synchronous readback. The recorded experiment uses one Tiny ImageNet ResNet-18 clustered stream (seed 41), two paired CPU/NPU repetitions, and a single hybrid replay. The causal video policies were evaluated in software.

The portable SystemVerilog core, test bench, archived real and stress inputs, and out-of-context timing/resource flow are under `controller/`. With Vivado 2025.2, start in a new `controller/work/sim` directory and run the following commands. The 4,096 stress transactions belong to simulation. The board readbacks cover the 156 real updates.

```bash
xvlog -sv ../../src/txn_guard.sv ../../src/tb.sv
xelab tb -s cert_tb -timescale 1ns/1ps
xsim cert_tb -runall -testplusarg REAL
xsim cert_tb -runall
vivado -mode batch -source ../../src/route.tcl
```

The revision's hardware audit recomputed the median and 95th-percentile times, matched all 9,984 hybrid predictions and decoded all 156 recorded published states against the reference. Neither the software video comparison nor the recalibration study uses board timings as a performance proxy.

The [sliding-window sensitivity protocol](PROTOCOL_windows.md) specifies the stride-one, within-recording populations at 10, 20 and 40 frames. Run `python evidence/windows.py --out rebuilt/windows` from the revision root to reproduce all 18 exposure counts and the archived controllers’ realised window counts.
