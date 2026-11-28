# Tiny ImageNet inputs to the physical replay

The RK3588 received one constructed 200-class image sequence. Obtain the Tiny ImageNet 200 archive from Stanford CS231n and extract its `tiny-imagenet-200` directory. Its labelled validation split supplies the targets and its training split supplies the reference images. The script also accepts the historical arrangement `val/<synset>/<basename>.JPEG` when the original `val_annotations.txt` is present. [Stanford dataset download](https://cs231n.stanford.edu/tiny-imagenet-200.zip)

From the revision root, reconstruct the ordered target, omitted tail, source populations and calibration draw indices with Python 3.11+ and NumPy. To reconstruct the two input tensor files as well, add `--tensors`. The exact tensor check was run with PyTorch 2.7.1+cu128, torchvision 0.22.1+cu128, Pillow and a GeForce RTX 5070 Ti. The chosen output directory needs about 1.2 GB for the tensors.

```sh
python evidence/device_workload/rebuild.py /data/tiny-imagenet-200 --out /scratch/tiny-workload --tensors
```

## Target sequence and shifts

The validation pool has 50 images per class. Its zero-based indices refer to lexicographic synset order followed by lexicographic basename order. A NumPy PCG64 generator seeded with 41 permutes the 10,000 positions. The first 9,984 positions form 156 batches of 64. The remaining 16 positions are discarded before the phase assignment. For this seed, 184 classes retain 50 images and 16 classes retain 49. Eleven consecutive phases divide the retained batches as evenly as possible. Within each phase, a new random priority for the 200 classes groups images by class with a stable sort. The scheduler uses labels for this ordering. The online controller receives image features without labels.

| Batches (one-based) | Phase | Pixel transformation at 64 × 64, with channels in [0, 1] |
| --- | --- | --- |
| 1–15 | Clean | Original RGB |
| 16–30 | Low contrast | Multiply the deviation from 0.5 by 0.23 and add 0.5 |
| 31–44 | Clean | Original RGB |
| 45–58 | Dark | Multiply by 0.35 |
| 59–72 | Clean | Original RGB |
| 73–86 | Noise | Add independent Gaussian noise with standard deviation 0.18, then clip to [0, 1] |
| 87–100 | Clean | Original RGB |
| 101–114 | Defocus | Gaussian blur, 9 × 9 kernel, standard deviation 2.2 pixels |
| 115–128 | Clean | Original RGB |
| 129–142 | Cold colour cast | Multiply R, G and B by 0.48, 0.82 and 1.35 respectively, then clip to [0, 1] |
| 143–156 | Clean | Original RGB |

These are fixed transform strengths. The data exporter resets a CUDA generator to seed 2407 for each target style and processes validation images in their original order in chunks of 160, then gathers the stream positions. It resizes bilinearly to 112 × 112 with `align_corners=False` and applies ImageNet channel means (0.485, 0.456, 0.406) and standard deviations (0.229, 0.224, 0.225). The stored array uses FP16 NHWC. The live program casts one resident image at a time to float32 at the RKNN inference API. The final 200 entries of this array are clean source anchors used by the stepwise comparator.

### Quarter and return-to-clean diagnostics

Each quarter contains 39 batches (2,496 images). The phase schedule extends across quarter boundaries. The following correct-image counts use the historical NPU predictions in `../raw/hardware_expected.npz` and the reconstructed labels in `target.csv`.

| Quarter | Batches by input condition | Frozen | Anchor gate | Calibrated box |
| --- | --- | ---: | ---: | ---: |
| 1 | 24 clean, 15 contrast | 1,017 | 1,024 | 1,016 |
| 2 | 19 clean, 14 dark, 6 noise | 987 | 990 | 988 |
| 3 | 17 clean, 8 noise, 14 defocus | 757 | 762 | 759 |
| 4 | 25 clean, 14 cold | 1,055 | 1,059 | 1,057 |

The last 896 frames are clean. Frozen and box each give 438 correct there. Across all six clean phases they give 2,687 and 2,686 correct out of 5,440. Across the five corrupted phases they give 1,129 and 1,134 out of 4,544. Each phase contains distinct randomly assigned images. Changes in accuracy on a subsequent clean phase therefore combine input composition and any accumulated state effects.

## Source split and evidence

For each of the 200 training synsets, order its 500 filenames lexicographically and permute the positions with one advancing PCG64 sequence seeded at 1712. The first 128 images per class fit the source head. The next image forms an anchor. Eight images per class define the appearance basis. The following ten per class form the 2,000-image stratified held-out monitor. An earlier experiment also used the following 16 images per class. The remaining 337 per class define the uniform 67,400-file source population. Its sorted IDs are the indices used by the calibration sampler. PCG64 seed 184130 draws 4,000 indices with replacement, covering 3,896 distinct images. The NPU encodes each distinct clean calibration image once, followed by the 2,000 separate monitor images. The inverse map restores all 4,000 calibration scores in draw order.

The reconstruction was compared to the original project records before release. In the table below, paths refer to those original records.

| Quantity | Original evidence |
| --- | --- |
| Training allocation, ordered validation images and pixel transforms | `experiments/extract_tiny.py`, `results/rn18/manifest.json` and `results/rn18/metadata.json` |
| Historical 16-image training exclusion and calibration bank | `iteration/utility/source_extract.py`, `iteration/certificate_baselines/population_ids.txt`, `extract_calibration.py` and `calibration_draws.json` in the latter directory |
| Target order and phase assignment | `experiments/replay.py::schedule` and `results/rn18/replay_conditional_clustered_41.npz` |
| Target and source tensors | `hardware/src/npu_pixels.py`, `hardware/work/pixels_f16.npy`, `iteration/certificate_hardware/src/prepare_npu_sources.py` and `iteration/certificate_hardware/work/source_pixels.npy` |
| Deployed input format and source score reconstruction | `iteration/certificate_hardware/src/live_paired.py`, `extract_on_rk.py` and `golden.py` in the same directory |

All target IDs, labels, phases and styles, and all source monitor and calibration-pool memberships and draw indices matched the records. The historical and reconstructed arrays matched byte for byte, including the NumPy headers. `sha256.json` records those digests and the four reconstructed CSV digests. This check reran pixel preparation. The native board measurements in the paper come from the archived physical runs. Each device repetition reused this single seed and workload.
