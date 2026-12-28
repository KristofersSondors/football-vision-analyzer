"""Explicit, parent-balanced sampling for opt-in single-GPU crop experiments."""
import json
import math
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from football_vision.training.integrity import sha256_file

DEFAULT_MASSES = {"partial": .40, "blurred": .20, "easy": .25, "background": .15}


def build_parent_plan(records, masses=None):
    """Balance group -> source -> parent; extra crop views add no parent weight."""
    masses = DEFAULT_MASSES if masses is None else masses
    if not masses or any(type(v) not in (int,float) or not math.isfinite(v) or v <= 0 for v in masses.values()):
        raise ValueError("Sampling masses must be positive and finite")
    parents = {}
    seen = set()
    for record in records:
        iid = record["image_id"]
        if type(iid) is not int or iid in seen:
            raise ValueError("Image IDs must be unique integers")
        seen.add(iid)
        key,group,source = record["parent_key"],record["group"],record["source"]
        if not key or not source or group not in masses:
            raise ValueError("Each image needs a parent, source and supported group")
        parent = parents.setdefault(key,{"key":key,"group":group,"source":source,"image_ids":[]})
        if parent["group"] != group or parent["source"] != source:
            raise ValueError("Views of the same parent disagree on source or group")
        parent["image_ids"].append(iid)
    if not parents:
        raise ValueError("Cannot sample empty data")
    grouped = defaultdict(lambda:defaultdict(list))
    for parent in parents.values():
        grouped[parent["group"]][parent["source"]].append(parent)
    normalizer = sum(masses[g] for g in grouped)
    for group,sources in grouped.items():
        for source,items in sources.items():
            weight = masses[group]/normalizer/len(sources)/len(items)
            for parent in items:
                parent["weight"] = weight
                parent["image_ids"].sort()
    return sorted(parents.values(),key=lambda p:p["key"])


def create_sampler(parents, image_ids, *, num_samples, seed, epoch_getter=None):
    """Draw parents and views with separate RNGs so A/B parent draws can match."""
    import torch
    from torch.utils.data import Sampler

    if type(num_samples) is not int or num_samples <= 0:
        raise ValueError("Positive sample budget required")
    lookup = {iid:index for index,iid in enumerate(image_ids)}
    planned = [iid for p in parents for iid in p["image_ids"]]
    if len(lookup) != len(image_ids) or len(set(planned)) != len(planned) or set(planned) != set(lookup):
        raise ValueError("Sampling plan must cover exactly the training dataset")
    if any(not math.isfinite(p["weight"]) or p["weight"] <= 0 for p in parents):
        raise ValueError("Invalid parent sampling weight")

    class ParentViewSampler(Sampler):
        def __len__(self):
            return num_samples

        def __iter__(self):
            # Lightning may reuse one DataLoader for the entire fit. Resolve
            # epoch HERE, not when that loader was first constructed.
            epoch = epoch_getter() if epoch_getter is not None else 0
            if type(epoch) is not int or epoch < 0:
                raise ValueError("Sampling epoch must be a nonnegative integer")
            epoch_seed = seed + epoch * 1000
            parent_rng = torch.Generator().manual_seed(epoch_seed)
            view_rng = torch.Generator().manual_seed(epoch_seed+1)
            draws = torch.multinomial(torch.tensor([p["weight"] for p in parents],dtype=torch.double),
                                      num_samples,replacement=True,generator=parent_rng)
            for draw in draws.tolist():
                views = parents[draw]["image_ids"]
                choice = int(torch.randint(len(views),(1,),generator=view_rng))
                yield lookup[views[choice]]

    return ParentViewSampler()


@contextmanager
def balanced_training(config, *, project_root, dataset_dir):
    """Replace only the train loader, scoped to this call; never edit RF-DETR files."""
    spec = config.get("balanced_sampling")
    if spec is None:
        yield
        return
    from rfdetr.training.module_data import RFDETRDataModule
    from torch.utils.data import DataLoader

    path = (Path(project_root)/spec["plan_path"]).resolve()
    if sha256_file(path) != spec["plan_sha256"]:
        raise ValueError("Sampling plan changed")
    plan = json.loads(path.read_text())
    annotations = Path(dataset_dir)/"train/_annotations.coco.json"
    if plan["annotations_sha256"] != sha256_file(annotations):
        raise ValueError("Sampling plan belongs to another dataset")
    parents = build_parent_plan(plan["records"],plan["group_masses"])
    original = RFDETRDataModule.train_dataloader

    def loader(module):
        if module.trainer and module.trainer.world_size != 1:
            raise ValueError("Balanced experiment currently supports one GPU only")
        base = original(module)
        raw = getattr(base.dataset,"_dataset",base.dataset)
        if not hasattr(raw,"ids"):
            raise ValueError("Unsupported RF-DETR dataset: cannot verify COCO ID order")
        samples = spec["samples_per_epoch"]
        effective = base.batch_size*module.train_config.grad_accum_steps
        if samples % effective:
            raise ValueError("Sample budget must fill every gradient-accumulation window")
        sampler = create_sampler(parents,raw.ids,num_samples=samples,seed=config["seed"],
            epoch_getter=lambda: module.trainer.current_epoch if module.trainer else 0)
        kwargs = {"dataset":raw,"batch_size":base.batch_size,"sampler":sampler,
                  "collate_fn":base.collate_fn,"num_workers":base.num_workers,
                  "pin_memory":base.pin_memory,"drop_last":True,"worker_init_fn":base.worker_init_fn,
                  "persistent_workers":base.persistent_workers}
        if base.num_workers:
            kwargs["prefetch_factor"] = base.prefetch_factor
        return DataLoader(**kwargs)

    with patch.object(RFDETRDataModule,"train_dataloader",loader):
        yield
