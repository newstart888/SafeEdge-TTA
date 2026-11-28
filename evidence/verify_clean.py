"""Audit the released reconstruction in a fresh working directory."""
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def verify(feature_cache=None):
    with tempfile.TemporaryDirectory(prefix="paa-video-") as tmp:
        work = Path(tmp)
        audit = {"clean_tempdir": True}
        if feature_cache:
            shutil.copytree(HERE / "from_pixels", work, dirs_exist_ok=True)
            cache = work / "iteration/video/cache"
            cache.mkdir()
            for p in feature_cache.glob("session*.npz"):
                shutil.copyfile(p, cache / p.name)
            stages = ["video/evaluate.py", "video/shots/segment_eval.py", "video/shots/census.py"]
            for script in stages:
                subprocess.run([sys.executable, str(work / "iteration" / script)], check=True, stdout=subprocess.DEVNULL)
            with np.load(work / "iteration/video/shots/evidence.npz") as new, np.load(HERE / "raw/box_traces.npz") as orig:
                assert set(new.files) == set(orig.files)
                for key in orig.files:
                    np.testing.assert_array_equal(new[key], orig[key])
                audit.update(replayed_from_features=stages, matched_appearance_arrays=len(new.files))
        dest = work / "regenerated"
        subprocess.run([sys.executable, str(HERE / "regenerate.py"), "--out", str(dest)], check=True)
        matched = []
        for f in dest.iterdir():
            assert f.read_bytes() == (HERE / "generated" / f.name).read_bytes(), f.name
            matched.append(f.name)
        subprocess.run([sys.executable, str(HERE / "recalibrate.py"), "--output", str(work / "trials.csv")], check=True)
        assert (work / "trials.csv").read_bytes() == (HERE / "raw/recalibration_trials.csv").read_bytes()
        audit.update(recalibration_records_equal=40000, regenerated_files_equal=sorted(matched))
        return audit


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--core-feature-cache", type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    record = json.dumps(verify(args.core_feature_cache), indent=2) + "\n"
    if args.report:
        args.report.write_text(record, encoding="utf-8")
    print(record)
