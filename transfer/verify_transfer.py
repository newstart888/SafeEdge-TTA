"""Independently re-encode external frames and check every stored target decision and probe mask."""
import argparse
import csv
import hashlib
import io
import json
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.stats import binom
from scipy.stats import beta
import torch
from torchvision.models import ResNet18_Weights, resnet18

HERE = Path(__file__).resolve().parent


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def hash_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def selectors(scores):
    # Full stable sort gives the runner-up without reusing the partition implementation.
    ordered = np.sort(scores.astype(float), axis=1)
    gap = ordered[:, -1] - ordered[:, -2]
    peak = 1 / np.exp(scores.astype(float)-ordered[:, -1, None]).sum(1)
    return gap, peak


def verify_statistics(saved, record_masks, grouped):
    generated=HERE/"generated"
    summ={(r["method"],r["bank"]):r for r in read_csv(generated/"summary.csv")}
    paired={(r["method"],r["bank"],r["metric"]):r for r in read_csv(generated/"paired.csv")}
    objects=sorted({k[0] for k in grouped})
    draws=np.random.default_rng(4517).integers(len(objects),size=(10000,len(objects)))
    counts=defaultdict(lambda:np.zeros((len(objects),4),dtype=int))
    for (obj,view,method,bank),packed in record_masks.items():
        rows=grouped[obj,view]
        target_hits=sum(saved[i][method]==saved[i]["class_id"] for i in rows)
        ever_count=np.unpackbits(np.frombuffer(packed,dtype="u1")).sum()
        counts[method,bank][objects.index(obj)] += [len(rows),target_hits,int(ever_count),int(ever_count>100)]
    for (method,bank),matrix in counts.items():
        n,hits,ever,over=matrix.sum(0)
        row=summ[method,bank]
        assert np.isclose(100*hits/n,float(row["top1"]))
        assert np.isclose(100*ever/(2000*len(grouped)),float(row["mean_ever"]))
        assert int(row["over"])==over
        obj_over=np.sum(matrix[:,3]>0)
        cp=1 if obj_over==len(objects) else beta.ppf(.975,obj_over+1,len(objects)-obj_over)
        assert np.isclose(100*cp,float(row["object_over_upper95"]))
        ref=counts["margin_emp5",bank]
        for col,metric,den in [(1,"correct",matrix[:,0]),(2,"ever_pct",np.full(len(objects),6000))]:
            delta=matrix[:,col]-ref[:,col]
            lo,hi=np.quantile(100*delta[draws].sum(1)/den[draws].sum(1),[.025,.975])
            pair=paired[method,bank,metric]
            np.testing.assert_allclose([float(pair[k]) for k in ("difference_pp","lo","hi")],
                                       [100*delta.sum()/den.sum(),lo,hi],rtol=0,atol=1.e-10)
    return len(counts),len(paired)


def main(args):
    lock = HERE/"locked"
    raw = HERE/"records"
    digest = json.loads((lock/"sha256.json").read_text())
    for name in ("targets.csv", "monitors.csv", "rules.json"):
        assert hash_file(lock/name) == digest[name]
    assert hash_file(HERE/"protocol.md") == digest["protocol.md"]
    assert hash_file(args.archive) == digest["official_archive_sha256"]
    params = json.loads((lock/"rules.json").read_text())
    runtime = json.loads((raw/"runtime.json").read_text())
    assert runtime["lock_sha256"] == hash_file(lock/"sha256.json")
    model_weights = ResNet18_Weights.IMAGENET1K_V1
    model = resnet18(weights=model_weights).eval().to(args.device)
    tf = model_weights.transforms()
    head = np.load(args.cache/"head.npz")
    np.testing.assert_array_equal(head["W"], model.fc.weight.detach().cpu().numpy().T)
    np.testing.assert_array_equal(head["b"], model.fc.bias.detach().cpu().numpy())
    def historical_scores(name, ids=None):
        x = np.load(args.cache/f"{name}_clean.npy", mmap_mode="r")
        return (x if ids is None else x[ids]) @ head["W"] + head["b"]
    gap, peak = selectors(historical_scores("cal"))
    n = len(gap)
    ranks = np.arange(1,n+1)
    rank = int(ranks[binom.cdf(ranks-1,n,params["epsilon"])<=params["delta"]][-1])
    def tolerance(s):
        return np.nextafter(np.sort(s)[rank-1]*(1-1.e-12),0.)
    recalculated=dict(margin_cert=float(tolerance(gap)), msp_cert=float(tolerance(peak)),
                      margin_emp5=float(np.quantile(gap,.05)),
                      vote_strength=float(max(tolerance(gap),np.median(selectors(historical_scores("anchor"))[0]))))
    residual={key:value-params[key] for key,value in recalculated.items()}
    # Published thresholds come from the original FP32 head arithmetic. The current
    # BLAS may accumulate in a different order. Check the tolerance condition directly.
    assert params["margin_cert"] < np.sort(gap)[rank-1]
    assert params["msp_cert"] < np.sort(peak)[rank-1]
    np.testing.assert_allclose(list(residual.values()),0,rtol=0,atol=1.e-5)

    mon = read_csv(lock/"monitors.csv")
    banks = ("source","validation")
    obs = []
    for bank, feature in zip(banks, ("train_audit","val")):
        ids = [int(x["index"]) for x in mon if x["bank"]==bank]
        assert len(ids)==2000
        obs.extend(historical_scores(feature,ids))
    clean = np.asarray(obs,dtype="f8")
    mg, mp = selectors(clean)
    routes = {"margin_cert":mg<=params["margin_cert"],"margin_emp5":mg<=params["margin_emp5"],
              "msp_cert":mp<=params["msp_cert"]}
    eligibility = read_csv(raw/"eligibility.csv")
    for key, flags in routes.items():
        np.testing.assert_array_equal(flags,[x[key]=="True" for x in eligibility])
    record_masks = {}
    for row in read_csv(raw/"ever_masks.csv"):
        idx = (row["object"],row["view"],row["method"],row["bank"])
        assert idx not in record_masks
        record_masks[idx] = bytes.fromhex(row["mask_hex"])

    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.deterministic=True
    torch.set_num_threads(4)
    pm = read_csv(lock/"targets.csv")
    saved = read_csv(raw/"predictions.csv")
    assert len(pm)==len(saved) and all(all(row[k]==stored[k] for k in row)
                                      for row,stored in zip(pm,saved))
    grouped=defaultdict(list)
    for i,row in enumerate(pm):
        grouped[row["object"],row["view"]].append(i)
    with torch.inference_mode(), zipfile.ZipFile(args.archive) as archive:
        values=[]
        for offset in range(0,len(pm),64):
            xs=[]
            for row in pm[offset:offset+64]:
                with Image.open(io.BytesIO(archive.read(row["path"]))) as img:
                    xs.append(tf(img.convert("RGB")))
            values.extend(model(torch.stack(xs).to(args.device)).cpu().numpy())
    scores=np.asarray(values,dtype="f8")
    clean_gpu=torch.from_numpy(clean).to(args.device)
    clean_winner=clean_gpu.argmax(1)
    def ever(deltas):
        bits=torch.zeros(len(clean_gpu),device=args.device,dtype=torch.bool)
        # Test every state, also repeated states; release the temporary logit block each step.
        for offset in range(0,len(deltas),4):
            changes=torch.from_numpy(deltas[offset:offset+4]).to(args.device)
            winners=(clean_gpu.unsqueeze(0)+changes.unsqueeze(1)).argmax(2)
            bits |= (winners!=clean_winner).any(0)
        return bits.cpu().numpy()
    checked=0
    for (obj,view),idx in grouped.items():
        assert np.all(np.diff([int(pm[i]["frame"]) for i in idx])>0)
        x=scores[idx]
        winner=x.argmax(1)
        gap,peak=selectors(x)
        masks={"margin_cert":gap<=params["margin_cert"],"margin_emp5":gap<=params["margin_emp5"],
               "msp_cert":peak<=params["msp_cert"]}
        past=np.zeros_like(x)
        sums=np.zeros_like(x)
        for t in range(1,len(x)):
            first=max(0,t-params["history"])
            past[t]=np.bincount(winner[first:t],minlength=x.shape[1])/(t-first)
            sums[t]=x[first:t].sum(axis=0)
        full=past*params["vote_strength"]
        cap=past*params["margin_cert"]
        vote=(x+full).argmax(1)
        preds=dict(frozen=winner,vote=vote,mean=(x+sums).argmax(1),cap=(x+cap).argmax(1))
        unions=dict(frozen=np.zeros(len(clean),bool),vote=ever(full),mean=ever(sums),cap=ever(cap))
        for method,mask in masks.items():
            preds[method]=np.where(mask,vote,winner)
            unions[method]=unions["vote"] & routes[method]
        for method,pred in preds.items():
            np.testing.assert_array_equal(pred,[int(saved[i][method]) for i in idx])
            for bank,bits in zip(banks,np.split(unions[method],2)):
                assert np.packbits(bits).tobytes()==record_masks[obj,view,method,bank]
                checked+=1
    assert len(record_masks)==checked
    summary_rows,paired_rows=verify_statistics(saved,record_masks,grouped)
    out=dict(recordings=len(grouped),images=len(pm),methods=len(preds),source_banks=len(banks),
             probe_positions_per_bank=2000,order_statistic_rank=rank,calibration_rows=n,
             checked_target_decisions=len(pm)*len(preds),checked_recording_masks=checked,
             checked_probe_memberships=checked*2000,locked_manifest_verified=True,
             checked_summary_rows=summary_rows,checked_paired_cluster_intervals=paired_rows,
             float32_recalculation_minus_locked=residual,
             both_locked_cutoffs_strictly_below_current_rank=True,all_decisions_and_bits_equal=True,
             weights=model_weights.url,device=args.device)
    print(json.dumps(out,indent=2))
    if args.report:
        args.report.write_text(json.dumps(out,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive",type=Path)
    parser.add_argument("--cache",type=Path,required=True,help="Original ILSVRC pooled features and head")
    parser.add_argument("--device",default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--report",type=Path)
    main(parser.parse_args())
