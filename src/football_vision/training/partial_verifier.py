"""Group/source/parent-balanced linear probes on frozen crop features."""

from collections import defaultdict
from math import isfinite

import torch


def partial_sample_weights(records, masses):
    groups = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for index, row in enumerate(records):
        if row["group"] not in masses or not row["parent"] or not row["source"]:
            raise ValueError("Every crop needs an explicitly weighted group/source/parent")
        groups[row["group"]][row["source"]][row["parent"]].append(index)
    if set(groups) != set(masses) or any(not isfinite(v) or v <= 0 for v in masses.values()):
        raise ValueError("All positive group masses need examples")
    weights = torch.zeros(len(records), dtype=torch.float64)
    for group, sources in groups.items():
        for parents in sources.values():
            for views in parents.values():
                for index in views:
                    weights[index] = masses[group] / len(sources) / len(parents) / len(views)
    return (weights / weights.sum()).float()


def fit_partial_head(features, targets, weights, *, steps=300, seed=42):
    if features.ndim != 2 or len(features) != len(targets) or len(weights) != len(targets):
        raise ValueError("Matching feature/target/weight rows required")
    if set(targets.tolist()) != {0.0, 1.0} or not torch.isfinite(features).all():
        raise ValueError("Finite features and both classes required")
    if not torch.isfinite(weights).all() or not (weights > 0).all():
        raise ValueError("Finite positive weights required")
    weights = weights / weights.sum()
    mean = (features * weights[:, None]).sum(0)
    std = (((features - mean).square() * weights[:, None]).sum(0)).sqrt().clamp_min(.01)
    x = (features - mean) / std
    torch.manual_seed(seed)
    head = torch.nn.Linear(features.shape[1], 1)
    optimizer = torch.optim.AdamW(head.parameters(), lr=.01, weight_decay=.1)
    losses = []
    for step in range(steps):
        optimizer.zero_grad()
        loss = (torch.nn.functional.binary_cross_entropy_with_logits(head(x).flatten(), targets,
                reduction="none") * weights).sum()
        loss.backward()
        optimizer.step()
        if step % 50 == 0 or step == steps - 1:
            losses.append({"step": step, "weighted_train_loss": float(loss.detach())})
    return {"weight": head.weight.detach(), "bias": head.bias.detach(), "mean": mean, "std": std}, losses
