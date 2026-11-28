"""Recompute the routed predictions, source unions, and video-cluster intervals from cached features."""
from collections import defaultdict
import hashlib
import json
from math import exp, lgamma, log
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
IT = HERE.parents[1]
IMG = IT / "imagenet"
VID = IMG / "video_robust"


def read_json(path):
    return json.loads(path.read_text())


def gaps(scores):
    ordered = np.sort(scores, axis=1)
    return ordered[:, -1].astype("d") - ordered[:, -2].astype("d")


def source_radius(cal):
    # P[Bin(n,.05) <= k-1] <= .05 is the lower-tolerance rank convention.
    n = len(cal)
    mass = [exp(lgamma(n+1)-lgamma(i+1)-lgamma(n-i+1)+i*log(.05)+(n-i)*log(.95))
            for i in range(300)]
    k = int((np.cumsum(mass) <= .05).sum())
    assert k == 178
    return np.nextafter(sorted(gaps(cal))[k - 1] * (1.0 - 1e-12), 0.0)


def cosine_distance(first, second):
    a = first / np.linalg.norm(first, axis=1)[:, None]
    b = second / np.linalg.norm(second, axis=1)[:, None]
    return 1 - (a * b).sum(1)


def cut_level(clean, label, disturbed):
    pairs = np.hstack([cosine_distance(clean, x) for x in disturbed])
    rng = np.random.default_rng(701)
    other = [rng.choice(np.flatnonzero(label != y)) for y in label]
    q1 = np.quantile(pairs, .95)
    q2 = np.quantile(cosine_distance(clean, clean[other]), .05)
    return dict(same_q95=float(q1), different_q05=float(q2), threshold=float((q1+q2)/2))


def core_data():
    d = IT / "video"
    model = np.load(d / "source_model.npz")
    def load(s):
        return np.load(d / "cache" / f"session{s}.npz")
    def scores(a):
        return a["clean"].astype("d") @ model["w"] + model["b"]
    src = scores(load(9))
    basis = load(6)
    cut = cut_level(basis["clean"], basis["object"], [basis[k] for k in ("dim", "motion", "warm", "grain")])
    def streams():
        for s in (3, 7, 10):
            data = load(s)
            ids = np.lexsort((data["frame"], data["object"]))
            assert np.array_equal(ids, np.arange(len(ids)))
            y = data["object"][ids].astype(int) - 1
            yield s, scores(data)[ids], data["clean"][ids], y, np.eye(50, dtype=bool)[y]
    return (src[model["draw"]], scores(load(8)), {"protected": src, "heldout": scores(load(11))},
            cut, None, streams())


def vid_data():
    head = np.load(IMG / "cache/head.npz")
    def score(x):
        return x @ head["W"] + head["b"]
    def cache(name):
        return np.load(IMG / f"cache/{name}.npy")
    meta = lambda name: read_json(VID / f"metadata/{name}.json")
    locations = [x["path"] for x in read_json(VID / "frames.json")]
    mapping = meta("wnid_map")
    cat = {x[0]:int(i) for i, x in meta("imagenet_vid_class_index").items()}
    native = meta("imagenet_class_index")
    coarsen = np.array([cat.get(mapping.get(native[str(i)][0]), 30) for i in range(1000)])
    assert (coarsen != 30).sum() == 288
    labels = meta("labels")
    supported = np.zeros((len(locations), 31), bool)
    byclip = defaultdict(list)
    for i, f in enumerate(locations):
        supported[i, labels[f]] = True
        byclip[Path(f).parent.name].append((int(Path(f).stem), i))
    names = sorted(byclip)
    assert len(names) == 1109
    feat = np.load(VID / "pooled.npy")
    logits = score(feat)
    baselabel = np.array([y for _,y in read_json(IMG / "manifest.json")["splits"]["basis"]])
    cut = cut_level(cache("basis_clean"), baselabel,
                    [cache("basis_" + k) for k in ("dim", "motion", "warm", "grain")])
    def streams():
        archived = np.load(VID / "states_and_predictions.npz")
        for s in (41, 42, 43):
            names_in_order = np.random.default_rng(s).permutation(names)
            ids = np.array([i for name in names_in_order for _,i in sorted(byclip[name])])
            assert np.array_equal(ids, archived[f"{s}_ids"])
            clip = np.repeat(names_in_order, [len(byclip[name]) for name in names_in_order])
            yield s, logits[ids], feat[ids], clip, supported[ids]
    return (score(cache("cal_clean")), score(cache("anchor_clean")),
            {"protected":score(cache("train_audit_clean")), "heldout":score(cache("val_clean"))},
            cut, coarsen, streams())


def histories(scores, features, threshold, cuts):
    """Direct chronological slices, independently summed for each frame."""
    n, k = scores.shape
    winners = scores.argmax(1)
    changed = np.r_[False, cosine_distance(features[1:], features[:-1]) > threshold]
    prev = 0
    sums = np.empty((n, k))
    votes = None if cuts else np.zeros((n, k))
    for t in range(n):
        begin = max(prev, t - 16)
        sums[t] = np.sum(scores[begin:t], axis=0, dtype=float)
        if votes is not None and begin < t:
            ids, count = np.unique(winners[begin:t], return_counts=True)
            votes[t, ids] = count / (t - begin)
        if cuts and changed[t]:
            prev = t
    return sums, votes, changed


def routed_vote_ever(clean, can, history):
    """For each eligible source row compare every possible winning rival at its best history."""
    result = np.zeros(len(clean), bool)
    # Only times where the rival receives weight can overcome the frozen winner.
    h = np.ascontiguousarray(history.T)
    ifpositive = [np.flatnonzero(row > 0) for row in h]
    gain = h.max()
    witnesses = {}
    for i in np.flatnonzero(can):
        x = clean[i].astype(float)
        w = x.argmax()
        for c in np.flatnonzero(x[w] - x <= gain + 1e-12):
            if c == w or len(ifpositive[c]) == 0:
                continue
            key = (w, c)
            if key not in witnesses:
                t = ifpositive[c]
                witnesses[key] = t[np.argmax(h[c,t] - h[w,t])]
            best = witnesses[key]
            delta = (x[c] + h[c,best]) - (x[w] + h[w,best])
            if delta > 0 or (delta == 0 and c < w):
                result[i] = True
                break
            if abs(delta) < 1e-12:
                # Preserve the stored score-arithmetic tie convention at the threshold.
                t = ifpositive[c]
                right, left = x[c] + h[c,t], x[w] + h[w,t]
                if np.any((right > left) | ((right == left) & (c < w))):
                    result[i] = True
                    break
    return result


def mean_ever(clean, history):
    """Search for an explicit alternate winning class for each clean example."""
    fixed = clean.argmax(1)
    pending = np.arange(len(clean))
    for t in np.random.default_rng(922).permutation(len(history)):
        v = history[t]
        w = fixed[pending]
        c = v.argmax()
        challenger = clean[pending,c] + v[c]
        incumbent = clean[pending,w] + v[w]
        pending = pending[~((challenger > incumbent) | ((challenger == incumbent) & (c < w)))]
        if not len(pending):
            return np.ones(len(clean), bool)
    result = np.ones(len(clean), bool)
    for i in pending:
        result[i] = any(np.any((part + clean[i]).argmax(1) != fixed[i])
                        for part in np.array_split(history, 50))
    return result


def predictions(score, mapping):
    if mapping is None:
        return {"fine":score.argmax(1)}
    # Stable category-index tie handling by grouping candidate subclasses in VID order.
    allowed = np.flatnonzero(mapping < 30)
    allowed = allowed[np.argsort(mapping[allowed], kind="stable")]
    return {"native_void":mapping[score.argmax(1)],
            "restricted_30":mapping[allowed[score[:,allowed].argmax(1)]]}


def audit_set(folder, db, s, scores, features, clip, labels, settings, metrics):
    cuts = folder != HERE
    cal, radius, strength, threshold, monitors, mapping = settings
    predictions_saved = np.load(folder / "predictions.npz")
    risks = pd.read_csv(folder / "source_risk.csv")
    rows = pd.read_csv(folder / "streams.csv")
    clips = pd.read_csv(folder / "clips.csv")
    means, votes, detected = histories(scores, features, threshold, cuts)
    active = gaps(scores) <= radius
    class_ids, inverse = np.unique(clip, return_inverse=True)
    if cuts:
        true = np.r_[False, clip[1:] != clip[:-1]]
        r = pd.read_csv(folder / "cuts.csv").query("dataset == @db and stream == @s").iloc[0]
        obs = [true.sum(), detected.sum(), (true & detected).sum(), (~true & detected).sum(), (true & ~detected).sum()]
        assert (r[["true_cuts","detected","hit","false_alarm","miss"]].to_numpy() == obs).all()
    starts = np.r_[0, np.flatnonzero(clip[1:] != clip[:-1])+1]
    pos = np.arange(len(clip)) - np.repeat(starts, np.diff(np.r_[starts, len(clip)]))
    if votes is not None:
        votes *= strength
    modes = ("frozen", "causal_mean", "routed_mean") if cuts else ("frozen", "causal_mean", "routed_mean", "routed_vote")
    for name in modes:
        if name == "frozen":
            z = scores
        else:
            z = scores.astype("d")
            take = active if name.startswith("routed") else np.ones(len(scores), bool)
            z[take] += (votes if name == "routed_vote" else means)[take]
        for mode, pred in predictions(z, mapping).items():
            saved = predictions_saved[f"{db}_{s}_{name}_{mode}_pred"]
            assert np.array_equal(saved, pred), (folder,db,s,name,mode,"prediction",np.sum(saved!=pred))
            hit = labels[np.arange(len(pred)), pred]
            reported = rows.query("dataset==@db and stream==@s and method==@name and mode==@mode").iloc[0]
            assert int(reported.correct) == hit.sum() and int(reported.n) == len(hit)
            assert np.allclose([reported.top1,reported.eligibility,reported.radius], [100*hit.mean(),100*active.mean(),radius])
            byclip = clips.query("dataset==@db and stream==@s and method==@name and mode==@mode").copy()
            byclip["clip"] = byclip["clip"].astype(class_ids.dtype)
            byclip = byclip.set_index("clip").loc[class_ids]
            n = np.bincount(inverse)
            k = np.bincount(inverse, weights=hit)
            for tag, mask in (("",np.ones(len(pos),bool)),("start_",pos==0),("first_",pos<16),("after_",pos>=16)):
                obs_n = np.bincount(inverse, weights=mask)
                obs_correct = np.bincount(inverse, weights=mask&hit)
                assert np.array_equal(byclip[tag+"n" if tag else "frames"], obs_n)
                assert np.array_equal(byclip[tag+"correct"], obs_correct)
            g = (folder.name,db,mode,name)
            metrics.setdefault(g,[]).append((n,k))
    for monitor, clean in monitors.items():
        allowed = gaps(clean) <= radius
        anymean = mean_ever(clean, means)
        masks = dict(frozen=np.zeros(len(clean),bool), causal_mean=anymean, routed_mean=anymean & allowed)
        if not cuts:
            masks["routed_vote"] = routed_vote_ever(clean, allowed, votes)
        for name, mask in masks.items():
            recorded = predictions_saved[f"{db}_{s}_{monitor}_{name}_ever"]
            assert np.array_equal(np.packbits(mask), recorded), (db,s,monitor,name)
            r = risks.query("dataset==@db and stream==@s and monitor==@monitor and policy==@name").iloc[0]
            assert r.n == len(clean) and r.ever_count == mask.sum()
            assert np.allclose([r.ever_pct,r.possible_pct], [100*mask.mean(),100*allowed.mean()])
    return len(scores), len(modes), len(predictions(scores[:1], mapping))


def verify_intervals(folder, metrics):
    reported = pd.read_csv(folder / "paired.csv")
    audit = []
    for row in reported.itertuples():
        lookup = (folder.name,row.dataset,row.mode)
        baseline = metrics[(*lookup,"frozen")]
        ref = sum(k for _,k in baseline)
        n = sum(n for n,_ in baseline)
        delta = sum(k for _,k in metrics[(*lookup,row.policy)]) - ref
        rng = np.random.default_rng(12491)
        # Direct resampling of paired group totals, one entire identity/neighborhood per draw.
        sims = np.empty(10000)
        for t in range(len(sims)):
            ids = rng.choice(len(n), size=len(n), replace=True)
            sims[t] = 100*sum(delta[ids])/sum(n[ids])
        a,b = np.percentile(sims, [2.5,97.5])
        signed = 100 * delta.sum() / n.sum()
        assert np.allclose([signed,a,b], [row.delta_vs_frozen,row.lo,row.hi], atol=1e-12, rtol=0)
        audit.append(dict(dataset=row.dataset,mode=row.mode,policy=row.policy,delta_pp=signed,lo_pp=a,hi_pp=b))
    return audit


def main():
    metrics = {}
    checks = []
    for db, load in (("core",core_data),("vid",vid_data)):
        cal, anchor, monitors, level, mapping, streams = load()
        for k, v in level.items():
            assert np.isclose(v, read_json(HERE / "cuts/source_thresholds.json")[db][k], atol=1e-6,rtol=0)
        radius = source_radius(cal)
        strength = max(radius, float(np.median(gaps(anchor))))
        for stream, scores, features, clip, labels in streams:
            for folder in (HERE, HERE/"cuts"):
                counts = audit_set(folder, db, stream, scores, features, clip, labels,
                                   (cal, radius, strength, level["threshold"], monitors, mapping), metrics)
                checks.append(dict(dataset=db,stream=stream,reset_after_cut=folder!=HERE,frames=counts[0],
                                   prediction_vectors=counts[1]*counts[2],source_masks=2*counts[1],
                                   native_radius=radius,unrestricted_vote_gain=strength))
                print(db,stream,folder.name,"OK",flush=True)
    results = {"status":"passed","feature_level_audit":True,"stream_count":len(checks),
               "checks":checks,"whole_cluster_bootstrap_draws":10000,
               "paired_intervals":verify_intervals(HERE,metrics),
               "cut_paired_intervals":verify_intervals(HERE/"cuts",metrics),
               "scope":"Reconstructed cached-feature logits, numeric frame order, every prediction and packed clean monitor mask. Independently reproduced full, first-frame, first-16 and later-frame counts by clip, reported point estimates, whole-cluster intervals and observed cut confusion counts.",
               "independence":"No imports from evaluate.py or precomputed vote/mean source masks. Used native frozen feature caches, source model/calibration sample, release fine-to-coarse mapping and labeled frame manifest. Vote masks use exact ordered rival-pair extrema. Mean masks use explicit challenger witnesses with exhaustive fallback.",
               "files_sha256":{str(p.relative_to(HERE)):hashlib.sha256(p.read_bytes()).hexdigest()
                   for d in (HERE,HERE/"cuts") for p in (d/"paired.csv",d/"predictions.npz",d/"streams.csv",d/"source_risk.csv",d/"clips.csv")}}
    (HERE/"verification.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    with threadpool_limits(2):
        main()
