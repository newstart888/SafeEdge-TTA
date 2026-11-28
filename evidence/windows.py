"""Audit the reference population defined by all contiguous starts of a video window."""
import argparse
import csv
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.stats import binom

HERE = Path(__file__).resolve().parent


def valid_windows(data, session, length):
    frames = data[f"frame_{session}"].astype(int)
    objects = data[f"object_{session}"]
    cuts = np.flatnonzero((np.diff(frames) != 1) | (objects[1:] != objects[:-1])) + 1
    return np.concatenate([
        sliding_window_view(run, length)
        for run in np.split(np.arange(len(frames)), cuts) if len(run) >= length
    ])


def main(out):
    with (HERE / "raw/box_envelopes.csv").open() as stream:
        fixed = {row["method"]: float(row["radius"]) for row in csv.DictReader(stream)
                 if row["data"] == "session9"}
    out.mkdir(parents=True, exist_ok=True)
    with np.load(HERE / "raw/geometry_and_ids.npz") as data, np.load(HERE / "raw/box_traces.npz") as traces, \
            (out / "sliding_windows.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["length", "session", "policy", "radius", "exposed", "windows",
                         "ever_windows_target_s3", "ever_windows_target_s7", "ever_windows_target_s10"])
        rank = int(np.flatnonzero(binom.cdf(np.arange(200), 200, .05) <= .05)[-1] + 1)
        for length in (10, 20, 40):
            windows = {s: valid_windows(data, s, length) for s in (9, 11)}
            scores = {s: data[f"box_critical_{s}"][w].min(axis=1) for s, w in windows.items()}
            sample = np.random.default_rng(71003 + length).choice(scores[9], size=200, replace=True)
            threshold = np.partition(sample, rank - 1)[rank - 1]
            radii = {**fixed, "sliding": float(np.nextafter((1 - 1e-12) * threshold, 0.))}
            for s in (9, 11):
                for rule, radius in radii.items():
                    count = int((scores[s] <= radius).sum())
                    rates = [""] * 3
                    if s == 11 and rule in fixed:
                        rates = []
                        for target in (3, 7, 10):
                            changed = np.unpackbits(traces[f"s{target}_{rule}_ever"], count=len(data["frame_11"]))
                            rates.append(int(changed[windows[11]].any(axis=1).sum()))
                    writer.writerow([length, s, rule, radius, count, len(scores[s]), *rates])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "generated")
    main(parser.parse_args().out)
