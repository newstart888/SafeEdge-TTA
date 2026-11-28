# Independent source-only qualification of the three deployed selectors

The frozen ResNet-18 native-gap tolerance rule met the 5% source-exposure criterion. For its 353 eligible draws among 8,000, the simultaneous one-sided upper bound was 4.927%. The other selectors' upper bounds crossed 5%. Their observed fractions were below 5%, so this audit leaves their qualification unresolved.

| Fixed selector | Eligible / 8,000 | Observed (%) | Simultaneous upper (%) | Upper if the flagged draw is eligible (%) | Qualified at 5% |
|---|---:|---:|---:|---:|---|
| Tolerance native gap | 353 | 4.4125 | 4.92694 | 4.94009 | Yes |
| Empirical native gap | 384 | 4.8000 | 5.33421 | 5.34733 | No |
| Tolerance maximum softmax | 368 | 4.6000 | 5.12413 | 5.13726 | No |

The confidence level is at least 95% across these three fixed rules. Each upper limit is the exact one-sided binomial bound with tail probability 0.05/3 on the new draw. The result measures eligibility under the uniform law on the declared ImageNet training filenames as locally encoded with the native head. The random unit is the source file draw. The study adds a check on fixed deployed thresholds after earlier experiments, independently of which target histories changed predictions. No target recording enters this qualification.

## Sampling and pixel provenance

The protocol, ordered draw and rule digests were fixed before inference. [The protocol](PROTOCOL.md), [lock](lock.json), and [draws](draws.csv) document the internal sequence. The local pool excluded all 18,200 fit, basis and anchor filenames and matched the historical manifest size of 1,262,967 across 1,000 classes. Replaying the original seeds exactly matched the 4,000 previous calibration IDs and the 50,000 previous training-monitor IDs in order. Sampling afresh with replacement produced 7,982 distinct IDs among 8,000 positions. Twenty-three positions appeared in the historical calibration set and 313 in the old 50,000-draw audit, as can occur with independent sampling. Every selected position was scored.

The release includes each selected file's SHA-256, native gap and maximum-softmax score. The live files all decoded successfully and no selected RGB input was completely black. The local zero-length backup contained 78 paths and none matched the selected IDs. A further scan of same-stem auxiliary files found one draw, zero-based ID 7463, with a local repair candidate. Both the live and auxiliary files decode as 500 × 364 RGB, with different bytes and pixels. The manifest records filenames rather than an authoritative checksum for every original image. The primary run used the live file chosen by the fixed index. The sensitivity column counts that draw as eligible for all three rules, yielding worst-case eligible counts of 354, 385 and 369. Only this flagged provenance ambiguity enters the sensitivity calculation. [Flagged path and alternative file digest](provenance.json)

## Reproduction

From the release root, regenerate the summary without images using:

```sh
python holdout_audit/summarize.py
```

To reproduce acquisition and inference from an authorized local ILSVRC2012 tree and the archived torchvision V1 checkpoint, use fresh output directories:

```sh
python holdout_audit/freeze.py IMAGENET_ROOT --output DRAW_CHECK
python holdout_audit/score.py IMAGENET_ROOT --checkpoint RESNET18_F37072FD.pth --output PIXEL_REPLAY
python holdout_audit/provenance.py IMAGENET_ROOT --records PIXEL_REPLAY --output PIXEL_REPLAY/provenance.json
python holdout_audit/summarize.py --records PIXEL_REPLAY
```

Compare the regenerated draw digest with the release lock. Inference reads the released ordered draw. The input SHA-256 fields allow per-file comparison across trees, and the runtime metadata record the transform, software and GPU. The provenance scan reports repair evidence present in the particular source tree used. Use the released provenance record to reproduce the reported worst-case sensitivity. Raw images and checkpoint bytes are obtained under their respective access terms.
