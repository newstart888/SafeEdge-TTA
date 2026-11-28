"""Run the original video pipelines inside a separate build directory."""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PIPELINE = HERE / "from_pixels"
STAGES = {
    "core": ["video/extract.py", "video/evaluate.py", "video/shots/segment_eval.py",
             "video/shots/census.py", "source_matched/extract_s8.py", "temporal/core50/run.py",
             "temporal/core50/secondary.py"],
    "imagenet": ["imagenet/extract.py", "imagenet/evaluate.py", "imagenet/train_audit.py"],
    "vid": ["imagenet/video_robust/extract.py", "imagenet/video_robust/evaluate_video.py",
            "temporal/vid/temporal.py"],
    "compare": ["temporal/routing/evaluate.py", "temporal/routing/control/evaluate.py",
                "temporal/core50/shot_route/evaluate.py"],
}


def prepare(args):
    work = args.work.resolve()
    marker = work / ".paa-video-reproduction"
    if work.exists() and any(work.iterdir()) and not marker.is_file():
        raise ValueError("Choose an empty build directory or resume a previous reproduction directory.")
    work.mkdir(parents=True, exist_ok=True)
    marker.touch()
    shutil.copytree(PIPELINE, work, dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__"))
    env = dict(os.environ)
    it = work / "iteration"
    if "core" in args.stages:
        archive = args.core_archive
        if archive is None or not archive.is_file():
            raise ValueError("Supply --core-archive with the CORe50 cropped RGB ZIP.")
        with archive.open("rb") as stream:
            if hashlib.file_digest(stream, "md5").hexdigest() != "745f3373fed08d69343f1058ee559e13":
                raise ValueError("CORe50 archive MD5 differs from the released cropped RGB archive.")
        cache = it / "video/cache"
        cache.mkdir(exist_ok=True)
        target = cache / "core50_128x128.zip"
        if not target.exists():
            try:
                target.hardlink_to(archive.resolve())
            except OSError:
                shutil.copyfile(archive, target)
    if "imagenet" in args.stages:
        if args.imagenet_root is None or not (args.imagenet_root / "val").is_dir():
            raise ValueError("Supply --imagenet-root containing train/ and val/ synset directories.")
        env["ILSVRC2012_ROOT"] = str(args.imagenet_root.resolve())
    if "vid" in args.stages:
        if args.vid_archive is None or not args.vid_archive.is_file():
            raise ValueError("Supply --vid-archive with the authors' combined ImageNet-VID/YTBB .tar.gz.")
        env["VID_ROBUST_ARCHIVE"] = str(args.vid_archive.resolve())
    for stage in args.stages:
        for script in STAGES[stage]:
            path = it / script
            print(f"Running {script}", flush=True)
            subprocess.run([sys.executable, str(path)], cwd=path.parent, env=env, check=True)
    return it


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--core-archive", type=Path)
    parser.add_argument("--imagenet-root", type=Path)
    parser.add_argument("--vid-archive", type=Path)
    parser.add_argument("--stages", choices=list(STAGES), nargs="+", default=list(STAGES))
    print("Feature and result tree:", prepare(parser.parse_args()))
