# CORe50 figure photographs and numerical traces

The six PNGs in this directory reproduce the original benchmark crops byte-for-byte. The four PNGs under `full_size/` reproduce the 350 × 350 frames used in Fig. 2, as stored in the authors’ full-size RGB archive. The images are from CORe50 by Vincenzo Lomonaco and Davide Maltoni. The figure prints each full-size frame with an outline around its benchmark crop. The source images retain their original licence. [Dataset and download](https://vlomonaco.github.io/core50/) · [CC BY 4.0 licence](https://creativecommons.org/licenses/by/4.0/) · [Dataset paper, PMLR 78, 17–26 (2017)](https://proceedings.mlr.press/v78/lomonaco17a.html)

## Attribution and licence verification

The publishers' dataset page was checked on 28 November 2026. Its HTML contains a JSON-LD record of type `Dataset`, naming the work and both authors and stating the licence as “Creative Commons Attribution 4.0 International License.” The page also links the licence and identifies the 128 × 128 RGB archive. Section 2(a)(1) of CC BY 4.0 permits reproduction and sharing of all or part of the work. Section 3(a) specifies attribution, the source and licence links and change indications. This covers the credited source images in this scientific figure and its accompanying source package. [Dataset page](https://vlomonaco.github.io/core50/) · [Licence §§2–3](https://creativecommons.org/licenses/by/4.0/legalcode.en)

Suggested caption credit: “CORe50 images by Vincenzo Lomonaco and Davide Maltoni [10], resized for display under CC BY 4.0.” Link the licence in the caption and provide the dataset link with the dataset citation or in the data-availability statement. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · [CORe50](https://vlomonaco.github.io/core50/)

## Frame identities and selection

The session-9 sequence shows a handled cup (object 44). Its official frame indices 103–122 form an aligned 20-frame segment, index 648 in the stored zero-based segment census. We selected it because its minimum appearance-box first-tie radius gives the fifth order statistic among the 200 segment draws. The 1st, 10th and 20th arrivals appear in the strip. Frame 112 sets the minimum, 0.00263011004102138. The deployed segment radius, 0.00263011004101924, lies strictly below this score. Expressing both to five decimal places hides their strict ordering. The curve in `cup_trace.csv` contains all 20 original scores, including the separately calculated native top-two logit gaps.

The live examples come from session 3 and show object 1, a blue-and-white plug adapter. The frame-calibrated vote retains frozen class 2 on frame 129 and corrects frozen class 40 to class 1 on frame 170. The segment-calibrated vote corrects frozen class 4 to class 1 on frame 267. Fourteen of the preceding 16 frozen predictions on that arrival supported class 1. The measured native gap is 0.0000416197058663; the segment-calibrated vote cutoff is 0.000181651525341. See `target_decisions.csv`.

`manifest.csv` records original archive member names, frame IDs, roles, and individual SHA-256 hashes. `calibration_ecdf.csv` contains all unique values and their cumulative counts on each of the four sampled calibration banks (two scores, two units). The `mark_score` is obtained from the recomputed stored geometry and `deployed_cutoff` reports the original policy's stored value. The reconstruction checks their order and agreement to numerical precision.

## Reproduction

Use the original cropped RGB archive linked on the project page and run from the revision root. The extraction uses Python, NumPy and Pillow. `--out` accepts an optional separate output directory. Adding `--iteration PATH/TO/iteration` also reproduces the session-3 target decisions using the historical features and frozen head.

```sh
python illustrations/frames/extract.py /path/to/core50_128x128.zip --iteration /path/to/iteration
```

The original field of view is available in the authors’ full-size RGB collection. For each displayed image, `full_size_manifest.csv` gives the original ZIP member, SHA-256, and zero-based top-left coordinates and dimensions of the classifier crop in that image. Extracting the 128 × 128 patch reproduces every RGB value in the model’s source PNG. The figure embeds the four native 350 × 350 arrays at about 14.1 mm each when placed at 174 mm. [Original dataset downloads](https://vlomonaco.github.io/core50/#download) · [Full-size RGB archive](http://bias.csr.unibo.it/maltoni/download/core50/core50_350x350.zip)

```sh
python illustrations/frames/extract.py /path/to/core50_128x128.zip --wide-archive /path/to/core50_350x350.zip --out reproduced-frames
```
