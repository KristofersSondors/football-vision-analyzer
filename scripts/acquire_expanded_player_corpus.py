"""Acquire two public, publisher-paired MOT clips under a predeclared local split."""

import argparse
import json
import shutil
from pathlib import Path

import cv2
import gdown
import numpy as np
from acquire_player_identity_corpus import git_blob_sha1

from football_vision.pipeline import sha256_file

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/external/player-identities/expanded-publisher-v1"
OLD = OUT.parent / "soccertrack-multimatch-v1"
FILES = {
    "117093": {
        "local_split": "train",
        "publisher_split": "train",
        "video_id": "1bC1C5lOM-2AKX2Jmk-9Yk7klzYIh0uEF",
        "labels_id": "1E34_ZbiIAC558niv_v0jHUxML6tfxBYu",
    },
    "132831": {
        "local_split": "prospective_evaluation_only",
        "publisher_split": "challenge; labels publicly released after challenge",
        "video_id": "18Is-b5ApTHePpbaMvDYnVk1VGHBQ6gMR",
        "labels_id": "1DuuA1qGLeugqFIXlGfbxgcvd0DGQmsAj",
    },
}


def write(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2)


def prepare():
    OUT.mkdir(exist_ok=False)
    license_path = OLD / "LICENSE-DATA.txt"
    if "CC BY 4.0" not in license_path.read_text():
        raise ValueError("Publisher licence changed")
    shutil.copy2(license_path, OUT / license_path.name)
    metadata = json.loads((OLD / "canonical-file-metadata.json").read_text())
    write(
        OUT / "locked-plan.json",
        {
            "matches": FILES,
            "canonical": {
                path: metadata[path]
                for match in FILES
                for path in [f"mot/{match}.txt", f"mot/clips/{match}.mp4"]
            },
            "revision": "325bd4c57ee8e135ab652f3921d274526ada496b",
            "source": "https://atomscott.github.io/SoccerTrack-v2/",
            "mirror": "https://drive.google.com/drive/folders/1_o78gcL4j0xHxbRjSR1Evs4VLXCr2ncD",
            "attribution": "Atom Scott et al., SoccerTrack v2 (2025), arXiv:2508.01802",
            "license": "CC-BY-4.0",
            "license_sha256": sha256_file(license_path),
            "script_sha256": sha256_file(Path(__file__)),
            "rules": "117093 training only. 132831 prospective evaluation only: do not decode or parse labels until the trained candidate is fixed. Existing effective train 117092/118576/128058 and validation 118575 remain. 118577 and all old reserved windows untouched. Clip-disjoint does not establish venue/person disjointness. No gate acceptance, uploads, cloud, or security changes.",
        },
    )


def acquire():
    plan = json.loads((OUT / "locked-plan.json").read_text())
    if plan["script_sha256"] != sha256_file(Path(__file__)):
        raise ValueError("Acquisition code changed after split lock")
    if shutil.disk_usage(OUT).free < 15_000_000_000:
        raise OSError("Keep 15 GB free for checkpoints and datasets")
    for match, spec in plan["matches"].items():
        folder = OUT / match
        folder.mkdir(exist_ok=True)
        files = []
        for kind, remote, extension in [
            ("labels", f"mot/{match}.txt", "txt"),
            ("video", f"mot/clips/{match}.mp4", "mp4"),
        ]:
            target = folder / f"{match}.{extension}"
            if not target.exists():
                result = gdown.download(
                    id=spec[kind + "_id"], output=str(target), quiet=True, use_cookies=False
                )
                if result is None:
                    raise RuntimeError(f"Public mirror unavailable for {match} {kind}")
            canonical = plan["canonical"][remote]
            if target.stat().st_size != canonical["size"]:
                raise ValueError("Incomplete or different publisher release")
            if kind == "labels" and git_blob_sha1(target.read_bytes()) != canonical["oid"]:
                raise ValueError("Publisher label bytes do not match pinned release")
            files.append(
                {"kind": kind, "sha256": sha256_file(target), "bytes": target.stat().st_size}
            )
            print("ACQUIRED", match, kind, target.stat().st_size, flush=True)
        receipt = {"match": match, **spec, "files": files, "pixels_examined": False}
        if spec["local_split"] == "train":
            cap = cv2.VideoCapture(str(folder / f"{match}.mp4"))
            try:
                if not cap.isOpened() or cap.get(5) != 25:
                    raise ValueError("Incorrect source video pairing")
                count = int(cap.get(7))
                labels = np.loadtxt(folder / f"{match}.txt", delimiter=",")
                if len(labels) != count * 22 or labels[:, 0].max() != count - 1:
                    raise ValueError("Publisher clip and labels do not align")
                receipt["video_metadata"] = {
                    "width": int(cap.get(3)),
                    "height": int(cap.get(4)),
                    "fps": cap.get(5),
                    "frames": count,
                }
            finally:
                cap.release()
        write(folder / "acquisition.json", receipt)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "acquire"])
    {"prepare": prepare, "acquire": acquire}[parser.parse_args().stage]()
