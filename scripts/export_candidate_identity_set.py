"""Freeze reviewed candidate identities for diagnostics, not detector training."""
import argparse
import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path

from football_vision.training.integrity import sha256_file


def resolve_votes(votes):
    identities = {v for v in votes}
    if not identities or not identities <= {"ball","boot","uncertain"}:
        raise ValueError("Invalid candidate identity")
    if "uncertain" in identities or len(identities) != 1:
        return None
    return next(iter(identities))


def contained_file(root, relative):
    path = (root/relative).resolve()
    if Path(relative).is_absolute() or not path.is_relative_to(root.resolve()) or not path.is_file():
        raise ValueError("Missing or escaped sequence image")
    return path


def run(args):
    groups = defaultdict(list)
    provenance = {}
    for root in args.inputs:
        manifest_path, review_path = root/"manifest.json",root/"candidate-review.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        review = json.loads(review_path.read_text(encoding="utf-8"))
        if (manifest["status"] != "prepared_for_review"
            or manifest["records_sha256"] != review["source_records_sha256"]
            or review["author"] != "assistant_visual_review"
            or review["human_approved"] is not False):
            raise ValueError("Unexpected review provenance")
        provenance.update({str(p.resolve()):sha256_file(p) for p in (manifest_path,review_path)})
        decisions = {d["frame"]:d["identity"] for d in review["decisions"]}
        if len(decisions) != len(review["decisions"]):
            raise ValueError("Duplicate review decisions")
        frame_set = {s["candidate"]["frame_index"] for s in manifest["sequences"]}
        if frame_set != set(decisions):
            raise ValueError("Decisions must cover each extracted candidate exactly")
        for sequence in manifest["sequences"]:
            c = sequence["candidate"]
            index = c["frame_index"]
            expected = [index+o for o in (-10,-5,0,5,10)]
            if [f["frame_index"] for f in sequence["frames"]] != expected:
                raise ValueError("Unexpected temporal sampling")
            files = []
            for frame in sequence["frames"]:
                path = contained_file(root,frame["file"])
                if sha256_file(path) != frame["sha256"]:
                    raise ValueError("Sequence pixels changed after extraction")
                files.append(path)
            # One source-frame/candidate key prevents counting repeated reviews twice.
            key = (manifest["source_sha256"],index,c["detection_id"])
            groups[key].append((decisions[index],sequence,files,root))
    args.output.mkdir(parents=True,exist_ok=False)
    output = {"kind":"candidate-identity-diagnostic-set","training_eligible":False,
              "detector_training_export_permitted":False,"independent_evaluation":False,
              "review_author":"assistant_visual_review","human_approved":False,
              "source_review_sha256":provenance,"items":[],"withheld":[],
              "limitations":["Identity of centre proposal only; surrounding frames have no ball ground truth.",
                             "Boot does not mean no ball elsewhere in the crop.",
                             "One short training/development clip; cannot estimate unseen-match performance.",
                             "Requires broader, independently reviewed data before learned verifier training."]}
    for (source_hash,index,detection_id),entries in sorted(groups.items()):
        identity = resolve_votes([e[0] for e in entries])
        if identity is None:
            output["withheld"].append({"frame":index,"source_sha256":source_hash,
                                     "reason":"uncertain or conflicting identity"})
            continue
        reference = entries[0][1]
        if any(e[1]["candidate"] != reference["candidate"] or e[1]["crop_xywh"] != reference["crop_xywh"]
               or [f["sha256"] for f in e[1]["frames"]] != [f["sha256"] for f in reference["frames"]]
               for e in entries):
            raise ValueError("Duplicate candidate evidence differs")
        folder = args.output/f"{source_hash[:12]}-{index:06d}"
        folder.mkdir()
        files = []
        for path in entries[0][2]:
            target = folder/path.name
            shutil.copyfile(path,target)
            files.append({"file":target.relative_to(args.output).as_posix(),"sha256":sha256_file(target)})
        output["items"].append({"source_sha256":source_hash,"frame":index,"identity":identity,
                                "candidate":reference["candidate"],"crop_xywh":reference["crop_xywh"],
                                "frames":files,"duplicate_reviews":len(entries)-1})
    if any(sha256_file(Path(p)) != digest for p,digest in provenance.items()):
        raise ValueError("Review files changed during export")
    output["counts"] = dict(Counter(i["identity"] for i in output["items"]))
    output["withheld_count"] = len(output["withheld"])
    with (args.output/"manifest.json").open("x",encoding="utf-8") as handle:
        json.dump(output,handle,indent=2)
    print(json.dumps({"counts":output["counts"],"withheld":output["withheld_count"],"training_eligible":False}))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs",type=Path,nargs="+",required=True)
    p.add_argument("--output",type=Path,required=True)
    run(p.parse_args())
