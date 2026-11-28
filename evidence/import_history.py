"""Collect the recorded arrays and verify appearance-box results against cached features.

The historical tree is read-only. Running this optional importer needs the original
SafeEdge-TTA checkout and its session feature cache. The public regeneration command
uses the small numerical data products collected here.
"""
import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
RAW = HERE / "raw"
SOURCES = {
    "box_traces.npz": "video/shots/evidence.npz",
    "box_envelopes.csv": "video/shots/envelopes.csv",
    "box_sessions.csv": "video/shots/streams.csv",
    "box_census.csv": "video/shots/exact_census.csv",
    "vote_segment_sessions.csv": "temporal/core50/shot_route/session_results.csv",
    "vote_segment_intervals.csv": "temporal/core50/shot_route/summary.csv",
    "core_sessions.csv": "temporal/core50/sessions.csv",
    "vid_orders.csv": "temporal/vid/temporal_streams.csv",
    "routing_accuracy.csv": "temporal/routing/streams.csv",
    "routing_risk.csv": "temporal/routing/source_risk.csv",
    "routing_intervals.csv": "temporal/routing/paired.csv",
    "control_accuracy.csv": "temporal/routing/control/streams.csv",
    "control_risk.csv": "temporal/routing/control/source_risk.csv",
    "control_intervals.csv": "temporal/routing/control/paired.csv",
    "control_thresholds.json": "temporal/routing/control/calibration.json",
    "hardware_labelled_masks.npz": "certificate/labelled_audit/board_masks.npz",
    "hardware_labelled_counts.csv": "certificate/labelled_audit/board.csv",
    "hardware_expected.npz": "certificate_hardware/reports/expected.npz",
    "hardware_hybrid.npz": "certificate_hardware/reports/hybrid_live.npz",
    "hardware_local.npz": "certificate_hardware/reports/paired_live.npz",
    "hardware_readbacks.csv": "certificate_hardware/reports/hybrid_physical.csv",
    "hardware_scoring.json": "certificate_hardware/reports/offline_npu_score.json",
    "hardware_bounds.json": "certificate_hardware/reports/npu_bounds.json",
    "hardware_verified.json": "certificate_hardware/reports/verified.json",
    "cifar_calibration_trials.csv": "certificate/cifar_results/calibration_stress.csv",
}


def scores_at_zero(data, model):
    return data["clean"].astype(np.float64) @ model["w"] + model["b"]


def critical_scores(scores, support):
    winners = scores.argmax(1)
    gaps = scores[np.arange(len(scores)), winners, None] - scores
    denom = support[winners]
    ratios = np.full_like(gaps, np.inf)
    np.divide(gaps, denom, where=denom > 0, out=ratios)
    return ratios.min(1)


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def collect(project):
    iteration = project / "iteration"
    provenance = []
    for name, path in SOURCES.items():
        origin = iteration / path
        shutil.copyfile(origin, RAW / name)
        provenance.append(dict(record="raw/" + name, origin="iteration/" + path,
                               sha256=hashlib.sha256(origin.read_bytes()).hexdigest()))
    # Retain only hardware result lines. Vendor logs contain local machine details.
    vendor_records = []
    hw = iteration / "certificate_hardware/reports"
    for name, markers in [("xsim_stress.log", ("CERTIFICATE_XSIM_PASS",)),
                          ("route/utilization.rpt", ("| CLB LUTs ", "|   Register as Flip Flop ", "| Block RAM Tile ", "| DSPs "))]:
        lines = [line.strip() for line in (hw / name).read_text().splitlines()
                 if any(marker in line for marker in markers)]
        vendor_records.append(dict(record=name, sha256=hashlib.sha256((hw / name).read_bytes()).hexdigest(), lines=lines))
    (RAW / "synthesis_excerpt.json").write_text(json.dumps(vendor_records, indent=2) + "\n")
    video = iteration / "video"
    model = np.load(video / "source_model.npz")
    stored = np.load(RAW / "box_traces.npz")
    b = model["B"]
    support = np.zeros((b.shape[1], b.shape[1]))
    for axis, shifts in zip(b, model["shifts"].T):
        diff = axis[:, None] - axis[None, :]
        support += np.maximum(min(0, shifts.min()) * diff, max(0, shifts.max()) * diff)
    records = {}
    matrices = {}
    for session in [9, 11, 3, 7, 10]:
        with np.load(video / "cache" / f"session{session}.npz") as data:
            matrices[session] = scores_at_zero(data, model)
            records[f"object_{session}"] = data["object"]
            records[f"frame_{session}"] = data["frame"]
    for session in (9, 11):
        logits = matrices[session]
        top = np.partition(logits, -2, axis=1)[:, -2:]
        records[f"margin_{session}"] = top[:, 1] - top[:, 0]
        records[f"box_critical_{session}"] = critical_scores(logits, support)
    for row in read_rows(RAW / "box_envelopes.csv"):
        session = int(row["data"].removeprefix("session"))
        mask = records[f"box_critical_{session}"] <= float(row["radius"])
        np.testing.assert_array_equal(np.packbits(mask), stored[row["method"] + "_" + row["data"]])
    for session in [3, 7, 10]:
        for method in ["frame", "segment", "frozen"]:
            key = f"s{session}_{method}"
            offsets = -(stored[key + "_states"].astype(float) / 4096) @ b
            pred = (matrices[session] + offsets[np.arange(len(matrices[session])) // 64]).argmax(1)
            np.testing.assert_array_equal(pred, stored[key + "_pred"])
            monitor = matrices[11]
            frozen = monitor.argmax(1)
            changed = np.zeros(len(monitor), dtype=bool)
            for offset in np.unique(offsets, axis=0):
                changed |= (monitor + offset).argmax(1) != frozen
            np.testing.assert_array_equal(np.packbits(changed), stored[key + "_ever"])
    np.savez_compressed(RAW / "geometry_and_ids.npz", **records)
    (RAW / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("historical_project", type=Path)
    with threadpool_limits(limits=2):
        collect(parser.parse_args().historical_project.resolve())
