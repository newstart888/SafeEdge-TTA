# Frame and segment calibration for source prediction stability in video test-time adaptation

Research code, source draws, recording and monitor manifests, inference outputs and analysis for the video test-time adaptation study by Zhan Qu, Wanli Peng and Yuhuan Luo.

## Rebuild the five tables and eight figures

Use Python 3.12 and install Poppler so that the command `pdftops` is available. From the root of this checkout run:

```sh
python -m pip install -r requirements.txt
python rebuild.py --out rebuilt
```

The figures use the locally installed Times New Roman typeface. The shared [plot style](figure_style.mplstyle) falls back to Liberation Serif and then DejaVu Serif. Fonts supplied by the operating system can produce different glyphs and PDF hashes on different platforms. The figure PDFs embed their used glyph subsets. The repository contains no standalone font binaries.

The rebuild uses the supplied numerical records and credited figure images. It checks every table against the released rows, compares the matched maximum-softmax results to the saved per-recording counts and summary, and prints paths to the eight figure PDFs in manuscript order. This step runs on a CPU. The study-specific instructions below give the original benchmark access routes and requirements for full inference and device reproduction.

## Reproduce the experiments

| Question | Protocol, execution and evidence |
| --- | --- |
| Do rules fixed on ImageNet transfer to previously unused recordings? | [Washington instructions](transfer/README.md), [locked recording/frame list](transfer/locked/targets.csv), [per-recording outcomes](transfer/generated/recordings.csv), [paired estimates](transfer/generated/paired.csv), [independent implementation check](transfer/generated/independent_check.json) |
| What happens when each previously analysed CORe50 or Vid-Robust recording starts a separate stream? | [Recording replay instructions](experiments/README.md), [historical role of every released recording ID](experiments/split.csv), [recording statistics](experiments/summary/per_recording.csv) |
| Why do frame and segment exposure differ, and what recognition opportunities are lost? | [Historical evidence and pixel-reconstruction instructions](evidence/README.md), [predictions and geometry](evidence/raw), [per-segment figure data](evidence/generated/segment_source_data.csv) |
| How often does a new calibration bank produce an oversized eligible set? | [Fixed source-only protocol](evidence/PROTOCOL_calibration.md), [paired calibration trials](evidence/raw/recalibration_trials.csv), [recalibration code](evidence/recalibrate.py) |
| Which part ran on the embedded devices? | [Integer controller and hardware-audit instructions](evidence/README.md#deployment-scope-and-hardware-evidence), [timing reconstruction](evidence/generated/hardware_timing.csv) |
| Can the three already-fixed routers be qualified on new source draws? | [Independent source audit, selection and raw scores](holdout_audit/README.md), [simultaneous upper bounds](holdout_audit/summary.json) |
| How do outcomes change with the encoder, temporal predictor, update order and budget? | [Washington two-backbone study, exact model versions, raw reconstruction and verifier](predictor_study/README.md), [primary rows](predictor_study/generated/rows.tex), [paired budget sweep](predictor_study/generated/budget_summary.csv) |
| What happens after a real recording boundary or with a different uncertainty score? | [Boundary and softmax reanalysis](response_analysis/README.md) |
| How do ties, window start times and lengths affect exposure? | [All-rival geometry and exact calibration check](geometry_audit/README.md), [sliding-window protocol](evidence/PROTOCOL_windows.md), [window census](evidence/generated/sliding_windows.csv) |
| How do the tolerance and empirical cutoffs compare under the same maximum-softmax score? | [Retrospective matched control](softmax_control/README.md), [analysis protocol](softmax_control/PROTOCOL.md), [per-recording results](softmax_control/generated/per_recording.csv), [paired estimates](softmax_control/generated/summary.json) |

Table 1 uses the [fixed transfer rows](transfer/generated/main_rows.tex) and the [retrospective empirical softmax row](softmax_control/generated/softmax_rows.tex). The latter was evaluated after the original Washington transfer analysis.

The [method artwork](illustrations/README.md) combines measured calibration scores, actual state traces and [attributed CORe50 photographs](illustrations/frames/README.md). The [rival geometry figure](illustrations/rival/README.md) derives each line from frozen logits and the admissible update box. The other figures come from the [object comparison](transfer/plot_transfer.py), [template study](predictor_study/plot_predictors.py), [calibration-bank analysis](calibration_figure/make_figure.py), [segment audit](evidence/regenerate.py) and [device timers](deployment_figure/plot_deployment.py). Plotting uses Matplotlib with editable vector text and the supplied original device photograph. Each data figure is drawn from measured arrays or target/source records.

The lower tolerance rank controls source **exposure** under the declared sampling law. A monitor **ever-change** is a realised disagreement with a frozen prediction at any recorded state. Target accuracy uses each arriving labelled frame once. In the external test, every source monitor is fixed across methods and recordings. The object-cluster intervals condition on these banks and the frozen settings.

For full input acquisition see [official data access and terms](journal/data_access.md). The Washington rerun can use its public evaluation archive plus an authorised ImageNet tree, or the original ImageNet feature cache. The release includes sample IDs, masks, numerical outputs and source code. The method figure uses four credited CC BY 4.0 CORe50 camera views, each with the classifier crop outlined. The figure inventory identifies the original camera views and model crops, their licence and archive-member hashes. Obtain full benchmark archives and model weights from their original providers. Compact NumPy arrays are numerical data files and can be read individually from the code. Source, metadata and instructions are browsable without unpacking a project archive.
