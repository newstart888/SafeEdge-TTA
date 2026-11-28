"""Recreate the small appearance audit input from the original CORe50 feature tree."""
import argparse
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits


def extract(video, output):
    with np.load(video / "source_model.npz") as model, np.load(video / "cache/session9.npz") as session:
        with threadpool_limits(1):
            logits = session["clean"].astype(np.float64) @ model["w"] + model["b"]
        np.savez_compressed(output, logits=logits, B=model["B"], displacements=model["shifts"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path, help="Original or reconstructed iteration/video directory")
    parser.add_argument("output", type=Path, help="Destination .npz file")
    args = parser.parse_args()
    extract(args.video, args.output)
