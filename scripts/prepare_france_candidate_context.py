"""Export candidate-centred source contexts with the same timing as SoccerTrack."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from football_vision.training.integrity import sha256_file


def run(args):
    pilot = json.loads((args.pilot/"manifest.json").read_text(encoding="utf-8"))
    mined = json.loads((args.mined/"manifest.json").read_text(encoding="utf-8"))
    source = Path(pilot["source_video"])
    if sha256_file(source) != mined["source_sha256"] or pilot["source_sha256"] != mined["source_sha256"]:
        raise ValueError("Source hash differs")
    args.output.mkdir(parents=True,exist_ok=False)
    cap = cv2.VideoCapture(str(source))
    fps = cap.get(cv2.CAP_PROP_FPS)
    offsets = [round(s*fps) for s in (-.4,-.2,0,.2,.4)]
    report = {"source_sha256":mined["source_sha256"],"fps":fps,"offsets":offsets,
              "mining_sha256":sha256_file(args.mined/"manifest.json"),"sequences":[],
              "status":"preparing","training_labels_created":False}
    sheets = []
    try:
        for c in mined["candidates"]:
            frame = c["frame"]
            x,y,_,_ = c["source_crop_xywh"]
            bx,by,bx2,by2 = c["crop_bbox_xyxy"]
            cx,cy = x+(bx+bx2)/2,y+(by+by2)/2
            left = max(0,min(int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))-128,round(cx)-64))
            top = max(0,min(int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))-128,round(cy)-64))
            folder = args.output/c["id"]
            folder.mkdir()
            sequence = {"id":c["id"],"frame":frame,"confidence":c["confidence"],
                        "crop_xywh":[left,top,128,128],"identity":"unknown","frames":[]}
            cap.set(cv2.CAP_PROP_POS_FRAMES,frame+min(offsets))
            tiles = []
            for i in range(frame+min(offsets),frame+max(offsets)+1):
                ok,pixels = cap.read()
                if not ok or round(cap.get(cv2.CAP_PROP_POS_FRAMES)) != i+1:
                    raise ValueError("Source frame decode mismatch")
                if i-frame not in offsets:
                    continue
                crop = pixels[top:top+128,left:left+128]
                file = folder/f"{i}.png"
                if not cv2.imwrite(str(file),crop):
                    raise RuntimeError("Crop write failed")
                sequence["frames"].append({"file":file.relative_to(args.output).as_posix(),"sha256":sha256_file(file),"offset_seconds":(i-frame)/fps})
                tile = cv2.resize(crop,(256,256),interpolation=cv2.INTER_NEAREST)
                if i==frame:
                    cv2.rectangle(tile,(round((x+bx-left)*2)-2,round((y+by-top)*2)-2),
                                  (round((x+bx2-left)*2)+2,round((y+by2-top)*2)+2),(255,0,255),1)
                tile = cv2.copyMakeBorder(tile,30,0,0,0,cv2.BORDER_CONSTANT)
                cv2.putText(tile,f"{c['id']} {i-frame:+d}",(4,20),0,.45,(255,255,255),1)
                tiles.append(tile)
            sheets.append(np.hstack(tiles))
            report["sequences"].append(sequence)
        for start in range(0,len(sheets),4):
            if not cv2.imwrite(str(args.output/f"review-{start//4+1}.jpg"),np.vstack(sheets[start:start+4])):
                raise RuntimeError("Sheet write failed")
        report["status"]="ready_for_review"
    finally:
        cap.release()
        (args.output/"manifest.json").write_text(json.dumps(report,indent=2),encoding="utf-8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pilot",type=Path,required=True)
    p.add_argument("--mined",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    run(p.parse_args())
