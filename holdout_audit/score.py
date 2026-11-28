"""Score every frozen draw from pixels; retain the ordered scores and input hashes."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import io
import json
from pathlib import Path
import platform

import numpy as np
from PIL import Image, __version__ as pillow_version
import torch
import torchvision
from torchvision.models import resnet18, ResNet18_Weights

from freeze import BASE, HERE, digest


def score(root, checkpoint, device, output):
    lock = json.loads((HERE / "lock.json").read_text())
    for name, expected in lock["locked_sha256"].items():
        assert digest(BASE / name) == expected, name
    assert digest(HERE / "draws.csv") == lock["draws_sha256"]
    assert digest(checkpoint) == lock["checkpoint_sha256"]
    with (HERE / "draws.csv").open(newline="") as stream:
        draws = list(csv.DictReader(stream))
    assert len(draws) == 8000
    output.mkdir(parents=True, exist_ok=True)
    if any((output / name).exists() for name in ("scores.csv", "runtime.json")):
        raise FileExistsError("Choose an empty output directory for a new score run.")
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    weights = ResNet18_Weights.IMAGENET1K_V1
    transform = weights.transforms()
    model = resnet18(weights=None)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    model.eval().to(device)
    backup_ids = set()
    for backup in root.glob(".zero_backup_*"):
        backup_ids.update(p.relative_to(backup).as_posix() for p in backup.rglob("*") if p.is_file())

    def load(row):
        try:
            data = (root / row["path"]).read_bytes()
            with Image.open(io.BytesIO(data)) as image:
                rgb = image.convert("RGB")
                black = all(hi == 0 for lo, hi in rgb.getextrema())
                return (transform(rgb), hashlib.sha256(data).hexdigest(), int(black))
        except Exception as error:
            raise RuntimeError(f"Draw {row['draw']}, {row['path']}: {error}") from error

    keys = ["draw", "path", "file_sha256", "all_black", "in_zero_backup", "gap", "max_softmax"]
    records = []
    with ThreadPoolExecutor(max_workers=8) as pool, torch.inference_mode():
        for start in range(0, len(draws), 64):
            rows = draws[start:start + 64]
            images = list(pool.map(load, rows))
            batch = torch.stack([image for image, _, _ in images]).to(device)
            logits = model(batch).cpu().numpy().astype(np.float64)
            if not np.isfinite(logits).all():
                raise ValueError(f"Non-finite logits in batch starting at draw {start}.")
            top = np.partition(logits, -2, axis=1)[:, -2:]
            gap = top[:, 1] - top[:, 0]
            prob = 1 / np.exp(logits - logits.max(axis=1, keepdims=True)).sum(axis=1)
            for row, (_, sha, black), g, p in zip(rows, images, gap, prob):
                records.append([row["draw"], row["path"], sha, black, int(row["path"] in backup_ids), g, p])
            if (start + len(rows)) % 1024 == 0:
                print(f"Scored {start + len(rows)}/{len(draws)}", flush=True)
    # Publish scores only after every selected draw was decoded and scored.
    with (output / "scores.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(keys)
        writer.writerows(records)
    metadata = dict(draws=len(records), batch_size=64, inference="FP32 native logits, float64 score computation",
                    device=str(device), gpu=torch.cuda.get_device_name() if device == "cuda" else None,
                    cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(), transform=str(transform),
                    weights_url=weights.url, python=platform.python_version(), torch=torch.__version__,
                    torchvision=torchvision.__version__, pillow=pillow_version, numpy=np.__version__,
                    zero_backup_file_ids=len(backup_ids), selected_in_zero_backup=sum(r[4] for r in records),
                    black_draws=sum(r[3] for r in records), score_sha256=digest(output / "scores.csv"),
                    protocol_lock_sha256=digest(HERE / "lock.json"), score_script_sha256=digest(Path(__file__)))
    (output / "runtime.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metadata, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("imagenet", type=Path)
    parser.add_argument("--checkpoint", type=Path, default=Path(torch.hub.get_dir()) / "checkpoints/resnet18-f37072fd.pth")
    parser.add_argument("--output", type=Path, default=HERE)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    score(args.imagenet, args.checkpoint, args.device, args.output)
