"""Mine ball-model proposals on training context crops, without assigning labels."""
import argparse
import json
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from football_vision.common.config import load_config
from football_vision.detection import class_aware_nms, create_detector
from football_vision.training.integrity import _verify_review_export, sha256_file


def run(args):
    path = args.sequences/"manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    labels = Path(manifest["reviewed_labels_path"])
    if sha256_file(labels) != manifest["reviewed_labels_sha256"]:
        raise ValueError("Reviewed labels have changed")
    _verify_review_export(labels)
    config = load_config(args.config).ball_detector
    if config is None:
        raise ValueError("Ball detector required")
    config = replace(config,threshold=.15,class_thresholds={0:.15},tiled_class_ids=())
    output = {"status":"running","source_sha256":manifest["source_sha256"],
              "sequence_manifest_sha256":sha256_file(path),"reviewed_labels_sha256":sha256_file(labels),
              "checkpoint_sha256":sha256_file(Path(config.checkpoint_path)),
              "script_sha256":sha256_file(Path(__file__)),
              "threshold":.15,"inference_resolution":config.inference_resolution,
              "training_labels_created":False,"candidates":[],
              "limitations":["Training footage, not an independent detector benchmark.",
                             "Green boxes are inherited reviews; numbered magenta boxes are model proposals.",
                             "No overlap-based automatic positive or negative labels.",
                             "Inference on 256px crops, not the original full-frame deployment protocol."]}
    args.output.mkdir(parents=True,exist_ok=False)
    tiles = []
    try:
        detector = create_detector(config)
        for sequence in manifest["sequences"]:
            frame = sequence["centre_frame"]
            centre = next(f for f in sequence["frames"] if f["offset"] == 0)
            image = args.sequences/centre["file"]
            if sha256_file(image) != centre["sha256"]:
                raise ValueError("Sequence centre changed")
            pixels = cv2.imread(str(image))
            predictions = class_aware_nms(detector.detect(pixels,frame_index=frame,
                                  timestamp_seconds=frame/manifest["fps"]),iou_threshold=.3)
            tile = cv2.resize(pixels,(384,384),interpolation=cv2.INTER_NEAREST)
            bx,by,bw,bh = sequence["centre_bbox_xywh"]
            cv2.rectangle(tile,(round(bx*1.5),round(by*1.5)),(round((bx+bw)*1.5),round((by+bh)*1.5)),(0,255,0),1)
            for index,d in enumerate(sorted(predictions,key=lambda p:-p.confidence)):
                if d.label != "ball":
                    continue
                key = f"{frame}-{index}"
                b = d.bbox
                output["candidates"].append({"id":key,"frame":frame,"confidence":d.confidence,
                      "crop_bbox_xyxy":[b.x1,b.y1,b.x2,b.y2],"source_crop_xywh":sequence["crop_xywh"],
                      "review_status":"pending","identity":"unknown"})
                cv2.rectangle(tile,(round(b.x1*1.5),round(b.y1*1.5)),(round(b.x2*1.5),round(b.y2*1.5)),(255,0,255),1)
                cv2.putText(tile,f"{index}:{d.confidence:.2f}",(max(0,round(b.x1*1.5)),max(12,round(b.y1*1.5)-4)),0,.4,(255,0,255),1)
            tile = cv2.copyMakeBorder(tile,30,0,0,0,cv2.BORDER_CONSTANT)
            cv2.putText(tile,f"{frame} {sequence['centre_visibility']}",(6,20),0,.45,(255,255,255),1)
            tiles.append(tile)
            print(f"Frame {frame}: {len(predictions)} proposals",flush=True)
        for start in range(0,len(tiles),6):
            page = tiles[start:start+6]
            while len(page)%3:
                page.append(np.zeros_like(page[0]))
            sheet = np.vstack([np.hstack(page[i:i+3]) for i in range(0,len(page),3)])
            if not cv2.imwrite(str(args.output/f"proposals-{start//6+1}.jpg"),sheet):
                raise RuntimeError("Failed to save proposal sheet")
        output["status"] = "proposals_ready_for_visual_review"
    except BaseException as exc:
        output.update(status="failed",error=str(exc))
        raise
    finally:
        with (args.output/"manifest.json").open("x",encoding="utf-8") as handle:
            json.dump(output,handle,indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sequences",type=Path,required=True)
    parser.add_argument("--config",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    run(parser.parse_args())
