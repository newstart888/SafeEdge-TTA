"""Reconstruct the seed-41 Tiny ImageNet replay and its clean source inputs."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent


def splits(root):
    classes = sorted((root / "train").glob("n*"))
    if len(classes) != 200:
        raise ValueError("Expected the 200 Tiny ImageNet train synset directories")
    class_names = [directory.name for directory in classes]
    annotations = (root / "val" / "val_annotations.txt").read_text().splitlines()
    by_class = {name: [] for name in class_names}
    for line in annotations:
        image, name = line.split()[:2]
        by_class[name].append(image)

    rng = np.random.default_rng(1712)
    targets, anchors, monitor, pool = [], [], [], []
    for label, directory in enumerate(classes):
        names = sorted(by_class[directory.name])
        files = sorted((directory / "images").glob("*.JPEG"))
        if len(files) != 500 or len(names) != 50:
            raise ValueError(f"Incomplete image index for {directory.name}")
        picks = rng.permutation(len(files))
        anchors.append(files[picks[128]])
        monitor.extend(files[i] for i in picks[137:147])
        pool.extend(files[i] for i in sorted(picks[163:]))
        # The distributed archive and the historical class-folder tree share basenames.
        folder = root / "val" / "images"
        if not folder.is_dir():
            folder = root / "val" / directory.name
        targets.extend((folder / name, label) for name in names)
    draws = np.random.default_rng(184130).integers(len(pool), size=4000)
    return targets, anchors, monitor, pool, draws


def target_schedule(labels):
    rng = np.random.default_rng(41)
    order = rng.permutation(len(labels))
    used = len(order) // 64 * 64
    groups = np.array_split(order[:used].reshape(-1, 64), 11)
    shifts = rng.permutation(["dark", "defocus", "contrast", "cold", "noise"])
    ids, styles, phases = [], [], []
    for phase, group in enumerate(groups):
        flat = group.ravel()
        priority = rng.permutation(200)
        flat = flat[np.argsort(priority[labels[flat]], kind="stable")]
        ids.extend(flat)
        styles.extend([shifts[phase // 2] if phase % 2 else "clean"] * len(flat))
        phases.extend([phase] * len(flat))
    return np.array(ids), np.array(styles), phases, order[used:]


def write_csv(path, header, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def tensors(out, targets, ids, styles, anchors, unique_source, monitor):
    import torch
    from torch.nn import functional as F
    from PIL import Image
    sys.path.insert(0, str(HERE.parent / "from_pixels" / "experiments"))
    from extract_tiny import perturb

    def load(paths):
        rows = []
        for path in paths:
            with Image.open(path) as img:
                rows.append(np.array(img.convert("RGB")))
        return np.stack(rows)

    def allocate(filename, count):
        return np.lib.format.open_memmap(out / filename, mode="w+", dtype="<f2",
                                         shape=(count, 112, 112, 3))

    mean = torch.tensor([.485, .456, .406], device="cuda").view(1, 3, 1, 1)
    std = torch.tensor([.229, .224, .225], device="cuda").view(1, 3, 1, 1)

    def transform(raw, style, rng):
        x = torch.from_numpy(raw).cuda().permute(0, 3, 1, 2).float() / 255
        x = perturb(x, style, rng)
        x = (F.interpolate(x, (112, 112), mode="bilinear", align_corners=False) - mean) / std
        return x.permute(0, 2, 3, 1).half().cpu().numpy()

    target = allocate("pixels_f16.npy", len(ids) + len(anchors))
    raw = load([path for path, _ in targets])
    # The historical exporter draws noise on consecutive complete validation-file batches.
    for style in sorted(set(styles)):
        rng = torch.Generator(device="cuda").manual_seed(2407)
        for start in range(0, len(raw), 160):
            end = min(start + 160, len(raw))
            block = transform(raw[start:end], style, rng)
            positions = np.flatnonzero((styles == style) & (ids >= start) & (ids < end))
            target[positions] = block[ids[positions] - start]
    for start in range(0, len(anchors), 160):
        block = transform(load(anchors[start:start + 160]), "clean", None)
        target[len(ids) + start:len(ids) + start + len(block)] = block
    target.flush()

    source_files = unique_source + monitor
    source = allocate("source_pixels.npy", len(source_files))
    for start in range(0, len(source_files), 96):
        block = transform(load(source_files[start:start + 96]), "clean", None)
        source[start:start + len(block)] = block
    source.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tensors", action="store_true", help="Also regenerate the CUDA-prepared FP16 inputs")
    args = parser.parse_args()
    root, out = args.dataset.resolve(), args.out
    out.mkdir(parents=True, exist_ok=True)
    targets, anchors, monitor, pool, draws = splits(root)
    labels = np.array([label for _, label in targets])
    ids, styles, phases, tail = target_schedule(labels)
    write_csv(out / "target.csv", ["position", "phase", "style", "validation_index", "image", "label"],
              ((pos, phases[pos], styles[pos], i, targets[i][0].name, labels[i]) for pos, i in enumerate(ids)))
    write_csv(out / "excluded_tail.csv", ["validation_index", "image", "label"],
              ((i, targets[i][0].name, labels[i]) for i in tail))
    unique, inverse = np.unique(draws, return_inverse=True)
    write_csv(out / "source.csv", ["role", "file"],
              ((role, p.relative_to(root).as_posix()) for role, paths in
               [("anchor", anchors), ("monitor", monitor), ("population", pool)] for p in paths))
    write_csv(out / "draws.csv", ["pool_index", "unique_encoding_index"], zip(draws, inverse))
    if args.tensors:
        tensors(out, targets, ids, styles, anchors, [pool[i] for i in unique], monitor)
    expected = json.loads((HERE / "sha256.json").read_text())
    for name, digest in expected.items():
        if name.endswith(".npy") and not args.tensors:
            continue
        with (out / name).open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != digest:
            raise ValueError(f"{name} SHA-256 differs from the audited reconstruction: {actual}")
        print(f"{name} verified")


if __name__ == "__main__":
    main()
