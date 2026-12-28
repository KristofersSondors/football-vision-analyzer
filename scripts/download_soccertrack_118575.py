"""Acquire one CC-BY-4.0 full match from the publisher-linked PUBLIC Drive mirror.

No browser security changes, credential extraction, training or split admission.
Acquisition-only helper dependency: gdown==5.2.0 (not a training requirement).
Canonical HF files require login here; the publisher explicitly links this public
mirror. Published pinned HF byte sizes are checked, but no publisher SHA was
available without login: calculated local SHA-256 is not called publisher-verified.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

import cv2
import gdown
import requests

from football_vision.training.integrity import sha256_file
from football_vision.training.review import _write_json_atomic

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"data/external/soccertrack-v2/118575-full-match-v1"
REVISION = "325bd4c57ee8e135ab652f3921d274526ada496b"
FILES = [
    {"name":"118575_panorama_1st_half.mp4","drive_id":"1-FZNCqVSx8YleM2E7UK90-SAdNAlTeSD","expected_bytes":3550087937},
    {"name":"118575_panorama_2nd_half.mp4","drive_id":"1p6N77kKsZZffpzX2IfipLHCt7mZMoPiK","expected_bytes":3637099121},
]


def probe(path):
    result = subprocess.run(["ffprobe","-v","error","-select_streams","v:0",
        "-show_entries","stream=codec_name,width,height,avg_frame_rate,nb_frames,duration:format=duration,size",
        "-of","json",str(path)],capture_output=True,text=True,check=True)
    metadata = json.loads(result.stdout)
    duration = float(metadata["format"]["duration"])
    stream = metadata["streams"][0]
    if duration < 2400 or stream["width"] < 1920:
        raise ValueError("Not the expected full-length high-resolution half")
    capture = cv2.VideoCapture(str(path))
    samples = []
    try:
        for seconds in (10,duration/2,max(0,duration-10)):
            capture.set(cv2.CAP_PROP_POS_MSEC,seconds*1000)
            ok,pixels = capture.read()
            if not ok:
                raise ValueError(f"Could not decode sampled frame near {seconds:.1f}s")
            samples.append({"seconds":seconds,"width":pixels.shape[1],"height":pixels.shape[0]})
    finally:
        capture.release()
    return {"metadata":metadata,"sampled_decode_checks":samples,
            "full_frame_by_frame_decode_performed":False}


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/"acquisition-manifest.json").exists():
        raise FileExistsError("Completed acquisition already exists; refusing to overwrite")
    required = sum(f["expected_bytes"] for f in FILES)
    if shutil.disk_usage(OUT).free < required+10_000_000_000:
        raise OSError("Insufficient free space with a 10 GB safety reserve")
    # The licence is downloaded from the DATA licence, not the toolkit MIT licence.
    licence_url = "https://raw.githubusercontent.com/AtomScott/SoccerTrack-v2/main/LICENSE-DATA"
    licence = requests.get(licence_url,timeout=30)
    licence.raise_for_status()
    if "CC BY 4.0" not in licence.text:
        raise ValueError("Publisher data licence unexpectedly changed")
    (OUT/"LICENSE-DATA.txt").write_bytes(licence.content)
    state = {"status":"downloading","source":"publisher-linked public Google Drive mirror",
        "publisher_page":"https://atomscott.github.io/SoccerTrack-v2/",
        "mirror_folder":"https://drive.google.com/drive/folders/1LAteNdWaa1eJQ3vOVR8BziN2LoIsQlHc",
        "canonical_repo":"https://huggingface.co/datasets/atomscott/soccertrack-v2",
        "canonical_revision":REVISION,"match_id":"118575","paper_label":"M3",
        "publisher_split":"train","training_admitted":False,"new_training_started":False,
        "dataset_license":"CC-BY-4.0","data_license_url":licence_url,
        "attribution":"Atom Scott, Ikuma Uchida, Kento Kuroda, Yufi Kim and Keisuke Fujii. SoccerTrack v2 (2025). https://arxiv.org/abs/2508.01802",
        "license_sha256":sha256_file(OUT/"LICENSE-DATA.txt"),
        "started_at":datetime.now(UTC).isoformat(),"files":[]}
    _write_json_atomic(OUT/"download-status.json",state)
    lock = threading.Lock()
    def download(spec):
        path = OUT/spec["name"]
        print(f"Downloading {spec['name']} ({spec['expected_bytes']/1e9:.2f} GB)",flush=True)
        if path.exists() and path.stat().st_size == spec["expected_bytes"]:
            print("Rechecking existing complete-size file",spec["name"],flush=True)
        else:
            result = gdown.download(id=spec["drive_id"],output=str(path),quiet=True,
                                    use_cookies=False,resume=True)
            if result is None:
                raise RuntimeError(f"Public mirror download failed: {spec['name']}")
        if path.stat().st_size != spec["expected_bytes"]:
            raise ValueError(f"Mirror byte size differs from pinned canonical metadata: {spec['name']}")
        record = {**spec,"sha256":sha256_file(path),"publisher_sha256_verified":False,
                  "canonical_byte_size_matches":True,"video_checks":probe(path)}
        with lock:
            state["files"].append(record)
            _write_json_atomic(OUT/"download-status.json",state)
        print("Verified size, local hash and sampled video decode:",spec["name"],flush=True)
        return record
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(download,spec) for spec in FILES]
            while any(not f.done() for f in futures):
                total = sum(p.stat().st_size for p in OUT.iterdir() if p.is_file() and
                            (".mp4" in p.name or p.suffix==".tmp"))
                print(f"Downloaded on disk: {total/1e9:.2f}/{required/1e9:.2f} GB",flush=True)
                for future in futures:
                    if future.done() and future.exception():
                        raise future.exception()
                time.sleep(10)
            for future in futures:
                future.result()
        state.update(status="downloaded_verified",completed_at=datetime.now(UTC).isoformat(),
            total_bytes=sum(r["expected_bytes"] for r in state["files"]),
            usage_notes=["CC-BY-4.0: credit the authors, link the licence and indicate modifications when sharing derivatives.",
                "This is a training candidate. Review labels before admission; no existing split or model changed.",
                "Publisher ball/ tracks are event-anchored interpolations, not measured image-space ball bounding boxes.",
                "CC-BY footage does not remove restrictions inherited by existing models trained on other datasets."])
        _write_json_atomic(OUT/"acquisition-manifest.json",state)
        _write_json_atomic(OUT/"download-status.json",state)
        print("Full match acquisition complete:",OUT,flush=True)
    except BaseException as exc:
        state.update(status="failed",error=f"{type(exc).__name__}: {exc}")
        _write_json_atomic(OUT/"download-status.json",state)
        raise


if __name__ == "__main__":
    main()
