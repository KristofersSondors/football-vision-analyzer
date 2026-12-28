"""Acquire the authors' public football model and extract tensors without unsafe unpickling."""

import argparse
import hashlib
import json
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import requests
import torch
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/dependencies/sportsreid-provenance-v1"
MODEL_ID = "1To0Ww6_HxU2ITAlb4kQEgYExV-orwit8"
CONFIG_ID = "1xO4Qe7f4FwpXnEe39cn24FdRDg6F-LLu"
MODEL = OUT / "model.original.pth"
EXPORT = ROOT / "models/pretrained/reid/osnet_x1_0_sportsreid.pt"


def sha(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def write_json(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2)


def numeric_numpy_scalar(dtype, value):
    """Old checkpoints store numeric validation metrics as NumPy scalars."""
    if dtype.kind not in "biufc":
        raise ValueError("Only numeric NumPy checkpoint metadata is allowed")
    return np._core.multiarray.scalar(dtype, value)


def safe_checkpoint(path):
    unsafe = set(torch.serialization.get_unsafe_globals_in_checkpoint(path))
    allowed = {"numpy.core.multiarray.scalar", "numpy.dtype"}
    if unsafe - allowed:
        raise ValueError(f"Checkpoint contains unreviewed globals: {sorted(unsafe - allowed)}")
    # Narrow reviewed numeric metadata support, not arbitrary checkpoint classes.
    with torch.serialization.safe_globals(
        [
            (numeric_numpy_scalar, "numpy.core.multiarray.scalar"),
            np.dtype,
            type(np.dtype(np.float64)),
            type(np.dtype(np.float32)),
        ]
    ):
        return torch.load(path, map_location="cpu", weights_only=True)


def public_drive(session, file_id):
    response = session.get(
        "https://drive.google.com/uc",
        params={"export": "download", "id": file_id},
        stream=True,
        timeout=(20, 60),
    )
    response.raise_for_status()
    if "text/html" in response.headers.get("Content-Type", ""):
        html = response.text
        response.close()
        form = BeautifulSoup(html, "html.parser").find("form", id="download-form")
        if (
            form is None
            or urlparse(form.get("action", "")).hostname != "drive.usercontent.google.com"
        ):
            raise ValueError("Public download unavailable; do not change security/account settings")
        fields = {
            i.get("name"): i.get("value", "") for i in form.find_all("input") if i.get("name")
        }
        if fields.get("id") != file_id or fields.get("export") != "download":
            raise ValueError("Unexpected public download form")
        response = session.get(form["action"], params=fields, stream=True, timeout=(20, 60))
        response.raise_for_status()
    if "text/html" in response.headers.get("Content-Type", ""):
        response.close()
        raise ValueError("Received a web page, not the public model/config file")
    return response


def download():
    OUT.mkdir(parents=True, exist_ok=False)
    session = requests.Session()
    commit = session.get(
        "https://api.github.com/repos/sportsreid/sportsreid/commits/main", timeout=20
    )
    commit.raise_for_status()
    revision = commit.json()["sha"]
    fetched = {}
    for name in ["README.md", "LICENSE", "torchreid/models/osnet.py"]:
        url = f"https://raw.githubusercontent.com/sportsreid/sportsreid/{revision}/{name}"
        response = session.get(url, timeout=20)
        response.raise_for_status()
        destination = OUT / (name.replace("/", "_") + ".txt")
        with destination.open("xb") as stream:
            stream.write(response.content)
        fetched[name] = {"url": url, "sha256": sha(destination)}
    if MODEL_ID not in (OUT / "README.md.txt").read_text():
        raise ValueError("Official README does not link the expected model")
    response = public_drive(session, CONFIG_ID)
    with response, (OUT / "osnet_config.yaml").open("xb") as stream:
        for chunk in response.iter_content(1024 * 1024):
            stream.write(chunk)
    response = public_drive(session, MODEL_ID)
    length, last_report = 0, 0
    with response, MODEL.open("xb") as stream:
        for chunk in response.iter_content(4 * 1024 * 1024):
            length += len(chunk)
            if length > 1_200_000_000:
                raise ValueError("Public model exceeds declared 1.2GB acquisition cap")
            stream.write(chunk)
            if length - last_report >= 64 * 1024 * 1024:
                print("Public sports model downloaded MiB:", length // (1024 * 1024), flush=True)
                last_report = length
    write_json(
        OUT / "download-manifest.json",
        {
            "repository": "https://github.com/sportsreid/sportsreid",
            "revision": revision,
            "model_source": f"https://drive.google.com/file/d/{MODEL_ID}/view",
            "model_bytes": length,
            "model_sha256": sha(MODEL),
            "config_source": f"https://drive.google.com/file/d/{CONFIG_ID}/view",
            "config_sha256": sha(OUT / "osnet_config.yaml"),
            "source_files": fetched,
            "license_boundary": "Repository code MIT; keep weight use research-only until deployment terms reviewed. "
            "No SoccerNet dataset download, account login or NDA acceptance.",
        },
    )


def sanitize():
    manifest = json.loads((OUT / "download-manifest.json").read_text())
    if sha(MODEL) != manifest["model_sha256"]:
        raise ValueError("Original model changed")
    # Do not disable weights_only or execute remote source to load a model.
    checkpoint = safe_checkpoint(MODEL)
    if not isinstance(checkpoint, dict):
        raise TypeError("Expected a plain checkpoint mapping")
    state = checkpoint.get("state_dict", checkpoint)
    if (
        not isinstance(state, dict)
        or not state
        or any(not isinstance(v, torch.Tensor) for v in state.values())
    ):
        raise ValueError("Expected a string-to-tensor state dictionary")
    normalized = {k.removeprefix("module."): v for k, v in state.items()}
    if len(normalized) != len(state):
        raise ValueError("Model key normalization collided")
    retained = {
        k: v.detach().cpu().clone()
        for k, v in normalized.items()
        if not k.startswith("classifier.")
    }
    if EXPORT.exists():
        raise ValueError("Never overwrite a model artifact")
    with EXPORT.open("xb") as stream:
        torch.save(
            {
                "state_dict": retained,
                "model_name": "osnet_x1_0",
                "preprocess": "resize",
                "source_sha256": manifest["model_sha256"],
            },
            stream,
        )
    write_json(
        OUT / "tensor-export.json",
        {
            "original_sha256": manifest["model_sha256"],
            "export": str(EXPORT),
            "export_sha256": sha(EXPORT),
            "original_checkpoint_keys": list(checkpoint)[:20],
            "source_tensors": len(normalized),
            "retained_tensors": len(retained),
            "discarded_training_classifier": [k for k in normalized if k not in retained],
            "weights_only": True,
            "reviewed_metadata_globals": [
                "numpy.core.multiarray.scalar(numeric only)",
                "numpy.dtype",
                "numpy.float64/float32 dtypes",
            ],
            "epoch": int(checkpoint["epoch"]) if "epoch" in checkpoint else None,
            "graph_requirement": "SportsReID explicitly omits final FC ReLU. Do not run this through the "
            "generic OSNet graph without matching that behavior.",
        },
    )
    print(
        "Safely extracted tensors:",
        len(retained),
        "export bytes:",
        EXPORT.stat().st_size,
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["download", "sanitize"])
    stage = parser.parse_args().stage
    download() if stage == "download" else sanitize()
