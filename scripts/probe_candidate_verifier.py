"""Offline linear feasibility probe. No deployable verifier or detector is trained.

Compare central-frame gradient histograms with added frame differences using leave-one-match-out
fits. Diagnostic fitting is explicitly separate from detector training exports.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from football_vision.training.integrity import sha256_file


def features(images, temporal):
    if len(images) != 5 or any(im is None or im.shape != (128,128,3) for im in images):
        raise ValueError("Exactly five 128px BGR context crops required")
    gray = [cv2.cvtColor(im[32:96,32:96],cv2.COLOR_BGR2GRAY) for im in images]
    gy,gx = np.gradient(gray[2].astype(np.float64))
    magnitude = np.hypot(gx,gy)
    bins = (np.mod(np.arctan2(gy,gx),np.pi)*9/np.pi).astype(int).clip(0,8)
    cells=[]
    for row in range(0,64,8):
        for column in range(0,64,8):
            values=np.bincount(bins[row:row+8,column:column+8].ravel(),
                weights=magnitude[row:row+8,column:column+8].ravel(),minlength=9)
            cells.append(values/max(np.linalg.norm(values),1e-9))
    base=np.concatenate(cells)
    base /= max(np.linalg.norm(base),1e-9)
    if not temporal:
        return base
    reduced = [cv2.resize(im,(16,16),interpolation=cv2.INTER_AREA).astype(np.float64)/255 for im in gray]
    motion = np.concatenate([(im-reduced[2]).ravel() for i,im in enumerate(reduced) if i != 2])
    motion /= max(np.linalg.norm(motion),1e-9)
    return np.concatenate([base,motion])


def fit_probe(x,y,regularization=.1):
    if set(y.tolist()) != {0,1}:
        raise ValueError("Both classes required in the fitting match")
    if regularization <= 0:
        raise ValueError("Positive regularization required")
    design = np.column_stack([x,np.ones(len(x))])
    weight = np.array([len(y)/(2*np.sum(y==label)) for label in y])
    weighted = design*np.sqrt(weight[:,None])
    target = (y*2-1)*np.sqrt(weight)
    return weighted.T@np.linalg.solve(weighted@weighted.T+regularization*np.eye(len(x)),target)


def predict_probe(x,weights):
    return np.column_stack([x,np.ones(len(x))])@weights


def counts(y,accepted):
    return {"real_candidates":int(np.sum(y==1)),"distractors":int(np.sum(y==0)),
            "balls_kept":int(np.sum((y==1)&accepted)),"balls_rejected":int(np.sum((y==1)&~accepted)),
            "distractors_kept":int(np.sum((y==0)&accepted)),"distractors_rejected":int(np.sum((y==0)&~accepted))}


def load_images(root,frames):
    images=[]
    for f in frames:
        path=(root/f["file"]).resolve()
        if not path.is_relative_to(root.resolve()) or sha256_file(path) != f["sha256"]:
            raise ValueError("Changed or escaped context image")
        images.append(cv2.imread(str(path)))
    return images


def run(args):
    soccer_path=args.soccer/"manifest.json"
    france_path=args.france/"manifest.json"
    review_path=args.france/"candidate-review.json"
    soccer=json.loads(soccer_path.read_text(encoding="utf-8"))
    france=json.loads(france_path.read_text(encoding="utf-8"))
    review=json.loads(review_path.read_text(encoding="utf-8"))
    if france["status"] != "ready_for_review" or france["offsets"] != [-24,-12,0,12,24] or france["fps"] != 60:
        raise ValueError("Unexpected France timing or status")
    if set(review["decisions"]) != {s["id"] for s in france["sequences"]}:
        raise ValueError("France review does not cover candidate set")
    if any(sha256_file(Path(p)) != h for p,h in soccer["source_review_sha256"].items()):
        raise ValueError("Soccer candidate review changed")
    records=[]
    for s in soccer["items"]:
        if s["identity"] not in {"ball","boot"}:
            raise ValueError("Uncertain Soccer labels forbidden")
        records.append({"id":f"soccer-{s['frame']}","match":"soccertrack-117092",
                        "label":int(s["identity"]=="ball"),"images":load_images(args.soccer,s["frames"]),
                        "detector_score":s["candidate"]["confidence"]})
    for s in france["sequences"]:
        identity=review["decisions"][s["id"]]
        if identity == "uncertain":
            continue
        if identity not in {"ball","nonball"}:
            raise ValueError("Unknown France identity")
        if [f["offset_seconds"] for f in s["frames"]] != [-.4,-.2,0,.2,.4]:
            raise ValueError("Mismatched temporal duration")
        records.append({"id":f"france-{s['id']}","match":"france-usa",
                        "label":int(identity=="ball"),"images":load_images(args.france,s["frames"]),
                        "detector_score":s["confidence"]})
    args.output.mkdir(parents=True,exist_ok=False)
    y=np.array([r["label"] for r in records])
    matches=np.array([r["match"] for r in records])
    result={"kind":"offline-feasibility-probe","production_eligible":False,"weights_exported":False,
            "input_sha256":{str(p.resolve()):sha256_file(p) for p in [soccer_path,france_path,review_path]},
            "script_sha256":sha256_file(Path(__file__)),"samples":len(records),
            "protocol":{"split":"leave-one-match-out","regularization":.1,"decision_margin":0,
                        "temporal_offsets_seconds":[-.4,-.2,0,.2,.4],"threshold_tuning":False},
            "limitations":["Tiny correlated assistant-reviewed dataset, not an independent benchmark.",
                            "No detector-training export or production verifier training is authorized by this probe.",
                            "RF-DETR has seen both matches during training; only probe fitting holds one match out.",
                            "Match, distractor type, lighting and candidate-mining differences are confounded.",
                            "Gradient histograms/frame differences are a cheap baseline, not a learned temporal vision network."],
            "folds":[]}
    for temporal in (False,True):
        x=np.array([features(r["images"],temporal) for r in records])
        for held in sorted(set(matches)):
            test=matches==held
            train=~test
            weights=fit_probe(x[train],y[train])
            scores=predict_probe(x[test],weights)
            result["folds"].append({"mode":"temporal" if temporal else "single_frame","held_out_match":held,
                "fitting_samples":int(np.sum(train)),"counts":counts(y[test],scores>=0),
                "detector_074_counts":counts(y[test],np.array([r["detector_score"]>=.74 for r,t in zip(records,test,strict=True) if t])),
                "predictions":[{"id":r["id"],"label":r["label"],"margin":float(score)}
                               for r,score in zip([r for r,t in zip(records,test,strict=True) if t],scores,strict=True)]})
    with (args.output/"report.json").open("x",encoding="utf-8") as handle:
        json.dump(result,handle,indent=2)
    print(json.dumps([{k:v for k,v in f.items() if k!="predictions"} for f in result["folds"]],indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--soccer",type=Path,required=True)
    p.add_argument("--france",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    run(p.parse_args())
