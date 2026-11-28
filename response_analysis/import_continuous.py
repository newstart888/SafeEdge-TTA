"""Extract per-arrival replay evidence from the original SafeEdge-TTA experiment checkout."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROUTES = ("margin_cert","margin_emp5","msp_cert")


def main(iteration, out):
    out.mkdir(parents=True, exist_ok=True)
    source_hashes = {}
    def track(name):
        path = iteration / name
        with path.open("rb") as stream:
            source_hashes[name] = hashlib.file_digest(stream,"sha256").hexdigest()
        return path
    def metadata(name):
        return json.loads(track("imagenet/video_robust/" + name + ".json").read_text(encoding="utf-8"))

    route = np.load(track("temporal/routing/predictions.npz"))
    controls = np.load(track("temporal/routing/control/traces.npz"))
    def predictions(dataset, stream, mode, frozen, full_vote):
        prefix = f"{dataset}_{stream}_"
        def arr(a,m):
            return a[f"{prefix}{m}_{mode}_pred"]
        np.testing.assert_array_equal(frozen,arr(route,"frozen"))
        np.testing.assert_array_equal(frozen,arr(controls,"frozen"))
        np.testing.assert_array_equal(arr(route,"routed_vote"),arr(controls,"margin_cert"))
        pred = {"frozen":frozen, "full_vote":full_vote, "full_mean":arr(route,"causal_mean"),
                "routed_mean":arr(route,"routed_mean")}
        pred.update({m:arr(controls,m) for m in ROUTES})
        return {m:np.asarray(p,dtype=np.uint8) for m,p in pred.items()}

    for session in (3,7,10):
        with np.load(track(f"temporal/core50/session{session}.npz")) as raw:
            clip = raw["object"]
            labels = (np.uint64(1) << (clip-1).astype(np.uint64))
            data = predictions("core",session,"fine",raw["frozen_pred"],raw["vote_pred"])
            np.savez_compressed(out/f"core_{session}_fine.npz",clip=clip, frame=raw["frame"],
                                accepted_mask=labels, **data)

    paths = [Path(r["path"]) for r in metadata("frames")]
    raw_labels = metadata("metadata/labels")
    accepted = np.array([sum(1 << int(k) for k in set(raw_labels[p.as_posix()])) for p in paths],np.uint64)
    names, clip_index = np.unique([p.parent.name for p in paths],return_inverse=True)
    assert len(names) == 1109
    frames = np.array([int(p.stem) for p in paths], np.int32)
    index = {v[0]:int(k) for k,v in metadata("metadata/imagenet_class_index").items()}
    categories = {v[0]:int(k) for k,v in metadata("metadata/imagenet_vid_class_index").items()}
    mapped = np.full(1000,30,np.uint8)
    for broad, narrow in metadata("metadata/rev_wnid_map").items():
        mapped[[index[wnid] for wnid in narrow]] = categories[broad]
    (out/"vid_recordings.txt").write_text("\n".join(names)+"\n",encoding="utf-8")
    with np.load(track("temporal/vid/temporal_traces.npz")) as raw:
        for seed in (41,42,43):
            ids = raw[f"{seed}_ids"]
            np.testing.assert_array_equal(np.sort(ids),np.arange(len(paths)))
            for mode in ("restricted_30","native_void"):
                native = mode == "native_void"
                def get(method):
                    a = raw[f"{seed}_{method}_{'native' if native else 'restricted'}"]
                    return mapped[a] if native else a
                data = predictions("vid",seed,mode,get("frozen"),get("unrestricted"))
                np.savez_compressed(out/f"vid_{seed}_{mode}.npz",clip=clip_index[ids].astype(np.int16),
                                    frame=frames[ids], accepted_mask=accepted[ids], **data)
    (out/"historical_source_sha256.json").write_text(json.dumps(source_hashes,indent=2,sort_keys=True)+"\n",encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("iteration",type=Path,help="Original checkout's iteration directory")
    parser.add_argument("--out",type=Path,default=HERE/"records")
    args = parser.parse_args()
    main(args.iteration,args.out)
