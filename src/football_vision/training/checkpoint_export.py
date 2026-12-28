"""Export local Lightning epoch weights with checksum-bound architecture metadata."""
from pathlib import Path

from football_vision.training.integrity import sha256_file


def export_epoch_weights(source, template, destination, *, expected_template_sha256):
    """Never deserialize arbitrary Python objects or carry optimizer state forward.

    Periodic Lightning snapshots omit inference architecture/class metadata. The
    unchanged architecture is taken from the explicitly bound starting checkpoint;
    every model tensor name and shape must match before writing a new artifact.
    """
    import torch

    source,template,destination=map(Path,(source,template,destination))
    if destination.exists():
        raise FileExistsError("Do not replace an exported checkpoint")
    if sha256_file(template)!=expected_template_sha256:
        raise ValueError("Architecture template checksum differs")
    initial=torch.load(template,map_location="cpu",weights_only=True)
    snapshot=torch.load(source,map_location="cpu",weights_only=True)
    if initial.get("args",{}).get("class_names")!=["ball"]:
        raise ValueError("Ball-only class metadata required")
    if not initial.get("model_name") or not isinstance(initial.get("model"),dict):
        raise ValueError("Identified architecture and model tensors required")
    state=snapshot.get("state_dict")
    if not isinstance(state,dict):
        raise TypeError("Periodic checkpoint has no state_dict")
    model={key.removeprefix("model."):value for key,value in state.items() if key.startswith("model.")}
    expected=initial["model"]
    if set(model)!=set(expected):
        raise ValueError("Epoch model tensor names differ from architecture template")
    for key,value in model.items():
        if (not isinstance(value,torch.Tensor) or value.shape!=expected[key].shape
                or not torch.isfinite(value).all()):
            raise ValueError(f"Invalid/mismatched epoch tensor: {key}")
    payload={key:initial[key] for key in ("args","model_name","model_config","rfdetr_version") if key in initial}
    payload.update(model=model,epoch=snapshot.get("epoch"),export_provenance={
        "source_checkpoint":str(source.resolve()),"source_sha256":sha256_file(source),
        "architecture_template_sha256":expected_template_sha256,
        "optimizer_state_exported":False,"metadata_source":"checksum-bound starting checkpoint"})
    destination.parent.mkdir(parents=True,exist_ok=True)
    torch.save(payload,destination)
    return {"path":str(destination.resolve()),"sha256":sha256_file(destination),"epoch":snapshot.get("epoch")}
