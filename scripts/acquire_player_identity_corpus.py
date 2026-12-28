"""Acquire public publisher-mirrored MOT clips into an isolated match-disjoint pool.

No Hugging Face gate acceptance, credentials, browser-policy changes, or uploads.
The held-out match is downloaded/checksummed but never decoded or label-parsed here.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

import cv2
import gdown
import requests

from football_vision.training.integrity import sha256_file

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/external/player-identities/soccertrack-multimatch-v1"
REVISION = "325bd4c57ee8e135ab652f3921d274526ada496b"
MATCHES = {
    "118575": {
        "split": "train",
        "video_id": "11Hy7QN9cI7N0fKRNjX_SYeCMnK_lXyb0",
        "labels_id": "16Gro5nViH_D8H71RagNUDD1sSFqxpDlt",
    },
    "118576": {
        "split": "validation",
        "video_id": "132fWwtSBIRuKVigIDK1odzQjz2mLXl3M",
        "labels_id": "1FxOiI9wz8EobXtuXYr7xCgihqg50NxYL",
    },
    "118577": {
        "split": "sealed_test",
        "video_id": "19X0_IHsVlDgurvKI6Dq_qLtHG-YZzhit",
        "labels_id": "1He6rF7Uaa1xJlmK3hEdH2AmxyKDVkiL1",
    },
}


def git_blob_sha1(content: bytes) -> str:
    return hashlib.sha1(b"blob " + str(len(content)).encode() + b"\0" + content).hexdigest()


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    if shutil.disk_usage(OUT).free < 5_000_000_000:
        raise OSError("Keep at least 5 GB of free disk space")
    tree_url = f"https://huggingface.co/api/datasets/atomscott/soccertrack-v2/tree/{REVISION}/mot?recursive=true&expand=false"
    response = requests.get(tree_url, timeout=30)
    response.raise_for_status()
    metadata = {row["path"]: row for row in response.json() if row["type"] == "file"}
    (OUT / "canonical-file-metadata.json").write_text(json.dumps(metadata, indent=2))
    license_url = "https://raw.githubusercontent.com/AtomScott/SoccerTrack-v2/main/LICENSE-DATA"
    license_response = requests.get(license_url, timeout=30)
    license_response.raise_for_status()
    if "CC BY 4.0" not in license_response.text:
        raise ValueError("Unexpected dataset license; inspect before downloading")
    (OUT / "LICENSE-DATA.txt").write_bytes(license_response.content)
    readme = OUT / "MOT-README.md"
    gdown.download(
        id="16r-eRymdGQ4djv8FHqfJYW-LVQZJhz-0", output=str(readme), quiet=True, use_cookies=False
    )
    if git_blob_sha1(readme.read_bytes()) != metadata["mot/README.md"]["oid"]:
        raise ValueError("Mirror README differs from the pinned canonical release")
    plan = {
        "created_at": datetime.now(UTC).isoformat(),
        "revision": REVISION,
        "source": "https://atomscott.github.io/SoccerTrack-v2/",
        "public_mirror": "https://drive.google.com/drive/folders/1N2Qx2qkFgRtpbHitl2Vh6sLVYGgqkWwn",
        "license": "CC-BY-4.0",
        "license_sha256": sha256_file(OUT / "LICENSE-DATA.txt"),
        "attribution": "Atom Scott et al. SoccerTrack v2 (2025), arXiv:2508.01802",
        "matches": MATCHES,
        "existing_training_match": "117092, already exposed, original import unchanged",
        "rules": "Match-disjoint experiment only. 118577 sealed: no pixels or labels examined. "
        "No existing training pools/splits changed. All three are publisher MOT-training matches. "
        "Local test is a new local holdout, not the publisher's official test split.",
        "identity_semantics": "Keys qualified by match, not verified cross-match real-person identity",
    }
    (OUT / "locked-acquisition-plan.json").write_text(json.dumps(plan, indent=2))

    def acquire(match_id, spec):
        folder = OUT / match_id
        folder.mkdir()
        files = []
        for kind, remote in [
            ("labels", f"mot/{match_id}.txt"),
            ("video", f"mot/clips/{match_id}.mp4"),
        ]:
            target = folder / f"{match_id}.{'txt' if kind == 'labels' else 'mp4'}"
            result = gdown.download(
                id=spec[f"{kind}_id"], output=str(target), quiet=True, use_cookies=False
            )
            if result is None or target.stat().st_size != metadata[remote]["size"]:
                raise ValueError(f"Download/size mismatch: {remote}")
            canonical_blob_verified = False
            if kind == "labels":
                canonical_blob_verified = (
                    git_blob_sha1(target.read_bytes()) == metadata[remote]["oid"]
                )
                if not canonical_blob_verified:
                    raise ValueError("Label bytes differ from canonical Git blob")
            files.append(
                {
                    "kind": kind,
                    "path": str(target),
                    "bytes": target.stat().st_size,
                    "sha256": sha256_file(target),
                    "canonical_git_blob_verified": canonical_blob_verified,
                    "publisher_video_sha256_verified": False,
                }
            )
            print(f"Acquired {match_id} {kind}: {target.stat().st_size} bytes", flush=True)
        record = {
            "match_id": match_id,
            "split": spec["split"],
            "publisher_mot_split": "train",
            "files": files,
            "pixels_inspected": False,
            "labels_parsed": False,
            "training_admitted": False,
        }
        if spec["split"] != "sealed_test":
            video = folder / f"{match_id}.mp4"
            capture = cv2.VideoCapture(str(video))
            try:
                record["video_metadata"] = {
                    "width": int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
                    "height": int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                    "fps": capture.get(cv2.CAP_PROP_FPS),
                    "frames": int(capture.get(cv2.CAP_PROP_FRAME_COUNT)),
                }
                if not capture.isOpened() or record["video_metadata"]["fps"] != 25:
                    raise ValueError("Unexpected MOT clip format")
            finally:
                capture.release()
        (folder / "acquisition.json").write_text(json.dumps(record, indent=2))
        return record

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(acquire, match, spec) for match, spec in MATCHES.items()]
        records = [future.result() for future in futures]
    (OUT / "acquisition-manifest.json").write_text(
        json.dumps(
            {
                **plan,
                "status": "downloaded_checksums_verified",
                "records": records,
                "training_started": False,
                "final_holdout_opened": False,
            },
            indent=2,
        )
    )
    print("Player identity corpus acquired; held-out match remains sealed.", flush=True)


if __name__ == "__main__":
    main()
