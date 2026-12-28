"""Mine actual displayed candidates for review, never automatic training labels."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from football_vision.training.integrity import sha256_file


def select_records(records, targets):
    balls = [r for r in records if r.get("label") == "ball" and r.get("track_id") is not None]
    if not balls:
        raise ValueError("No selected balls")
    chosen = {}
    for target in targets:
        row = min(balls,key=lambda r:(abs(r["frame_index"]-target),r["frame_index"]))
        chosen[row["frame_index"]] = row
    return [chosen[k] for k in sorted(chosen)]


def run(args):
    manifest_path = args.job / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["status"] != "succeeded":
        raise ValueError("Source job must have succeeded")
    source = Path(manifest["source_video"])
    if sha256_file(source) != manifest["source_sha256"]:
        raise ValueError("Source checksum mismatch")
    records_path = args.job / "detections.jsonl"
    records_hash = sha256_file(records_path)
    if manifest.get("records_sha256") != records_hash:
        raise ValueError("Recovery observation checksum mismatch")
    rows = select_records([json.loads(l) for l in records_path.read_text(encoding="utf-8").splitlines()],args.frames)
    args.output.mkdir(parents=True,exist_ok=False)
    report = {"status":"preparing", "source_job":str(args.job.resolve()),
              "source_sha256":manifest["source_sha256"],"records_sha256":records_hash,
              "script_sha256":sha256_file(Path(__file__)),
              "purpose":"Review actual displayed candidate identity, not whole-crop ball absence",
              "training_labels_created":False,"sequences":[]}
    cap = cv2.VideoCapture(str(source))
    sheets = []
    try:
        for row in rows:
            index = row["frame_index"]
            offsets = (-10,-5,0,5,10)
            if index-10 < 0 or index+10 >= int(cap.get(cv2.CAP_PROP_FRAME_COUNT)):
                continue
            b = row["bbox"]
            left = max(0,min(int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))-128,round((b["x1"]+b["x2"])/2)-64))
            top = max(0,min(int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))-128,round((b["y1"]+b["y2"])/2)-64))
            sequence = {"candidate":row,"crop_xywh":[left,top,128,128],
                        "review_status":"pending","candidate_identity":"unknown","frames":[]}
            folder = args.output / f"frame-{index:06d}"
            folder.mkdir()
            cap.set(cv2.CAP_PROP_POS_FRAMES,index-10)
            tiles = []
            for f in range(index-10,index+11):
                ok,pixels = cap.read()
                if not ok or round(cap.get(cv2.CAP_PROP_POS_FRAMES)) != f+1:
                    raise ValueError("Exact frame decode failed")
                if f-index not in offsets:
                    continue
                crop = pixels[top:top+128,left:left+128]
                file = folder / f"{f:06d}.png"
                if not cv2.imwrite(str(file),crop):
                    raise RuntimeError("Failed to export crop")
                sequence["frames"].append({"frame_index":f,"file":file.relative_to(args.output).as_posix(),
                                           "sha256":sha256_file(file),"has_ground_truth":False})
                tile = cv2.resize(crop,(256,256),interpolation=cv2.INTER_NEAREST)
                if f == index:
                    cv2.rectangle(tile,(round((b["x1"]-left)*2)-2,round((b["y1"]-top)*2)-2),
                                  (round((b["x2"]-left)*2)+2,round((b["y2"]-top)*2)+2),(255,0,255),1)
                tile = cv2.copyMakeBorder(tile,30,0,0,0,cv2.BORDER_CONSTANT)
                cv2.putText(tile,f"f{f}"+(f" candidate {row['confidence']:.2f}" if f==index else " context"),
                            (4,20),0,.45,(255,255,255),1)
                tiles.append(tile)
            sheets.append(np.hstack(tiles))
            report["sequences"].append(sequence)
        for start in range(0,len(sheets),4):
            if not cv2.imwrite(str(args.output/f"review-page-{start//4+1}.jpg"),np.vstack(sheets[start:start+4])):
                raise RuntimeError("Failed to export sheet")
        if sha256_file(records_path) != records_hash:
            raise ValueError("Input observations changed")
        report["status"] = "prepared_for_review"
    except BaseException as exc:
        report.update(status="failed",error=str(exc))
        raise
    finally:
        cap.release()
        with (args.output/"manifest.json").open("x",encoding="utf-8") as handle:
            json.dump(report,handle,indent=2)
    print(f"Prepared {len(sheets)} actual selected-candidate sequences")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--frames",type=int,nargs="+",default=[80,96,110,125,140,155,170,185,196,207,220,240])
    run(parser.parse_args())
