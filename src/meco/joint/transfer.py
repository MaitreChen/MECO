"""Directional transfer with fixed validation-selected configurations."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, replace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..data import settings
from .benchmark import dataset, save_predictions
from .learning import AFFECT, COG, COUNTS, JOINT

TASKS = ("SA", "ER", "VC", "AC", "CR", "MR")
EPOCHS = 80
DIAGNOSTIC_EPOCHS = (1, 5, 10, 20, 40, 80)
SHUFFLES = (104, 106, 109)


@dataclass(frozen=True)
class Config:
    width: int = 64
    depth: int = 2
    lr: float = 0.0003
    decay: float = 0.0001
    dropout: float = 0.2
    schedule: str = "cosine"
    warmup: int = 0
    clip: float = 0
    norm: bool = False
    cls: str = "weighted"
    reg: str = "mse"
    aux: float = 1
    stage: str = "constant"


@dataclass(frozen=True)
class Arm:
    name: str
    mode: str
    target: tuple
    auxiliary: tuple = ()
    shuffle: int | None = None

    @property
    def tasks(self):
        return self.target + self.auxiliary


def initial_arms():
    arms = [Arm(f"single_{TASKS[t]}", "full", (t,)) for t in JOINT]
    for name, target, source in (("affect", AFFECT, COG), ("cog", COG, AFFECT)):
        arms.append(Arm(f"within_{name}", "full", target))
        trial_ref = Arm(f"trial_within_{name}", "trial", target)
        arms.append(trial_ref)
        for mode in ("full", "partial", "gated", "trial"):
            for shuffle in (None, SHUFFLES[0]):
                tag = "real" if shuffle is None else "shuffled"
                arms.append(Arm(f"{mode}_{name}_{tag}", mode, target, source, shuffle))
    arms.append(Arm("symmetric_full", "full", JOINT))
    return arms


def pair_arms():
    for a in (1, 2, 3):
        for c in COG:
            for aux, target in ((a, c), (c, a)):
                for shuffle in (None, SHUFFLES[0]):
                    tag = "real" if shuffle is None else "shuffled"
                    yield Arm(
                        f"{TASKS[aux]}_to_{TASKS[target]}_{tag}",
                        "full",
                        (target,),
                        (aux,),
                        shuffle,
                    )


class Net(nn.Module):
    def __init__(self, features, arm, config):
        super().__init__()
        width = config.width
        self.arm = arm

        def layer(dim):
            parts = [nn.Linear(dim, width)]
            if config.norm:
                parts.append(nn.LayerNorm(width))
            return nn.Sequential(*parts, nn.ReLU(), nn.Dropout(config.dropout))

        routed = arm.mode in ("partial", "gated")
        self.shared = nn.Sequential(
            *(
                layer(features if i == 0 else width)
                for i in range(max(1, config.depth - int(routed)))
            )
        )
        self.affect, self.cognition = (layer(width), layer(width)) if routed else (None, None)
        self.gate = nn.Linear(width, 2) if arm.mode == "gated" else None
        self.heads = nn.ModuleDict({str(t): nn.Linear(width, COUNTS[t]) for t in arm.tasks})

    def forward(self, part):
        h = self.shared(part["x"])
        gates = None
        if self.affect is None:
            affect = cognition = h
        else:
            affect, cognition = self.affect(h), self.cognition(h)
            if self.gate is not None:
                gates = self.gate(h).sigmoid()
                a, c = gates[:, :1], gates[:, 1:]
                affect, cognition = (
                    a * affect + (1 - a) * cognition,
                    c * affect + (1 - c) * cognition,
                )
        if self.arm.mode == "trial" and any(t in AFFECT for t in self.arm.tasks):
            affect = pool_trials(affect, part)[part["ti"]]
        if any(t in COG for t in self.arm.tasks):
            cognition = part["pooling"] @ cognition
        return (
            {
                int(t): head(affect if int(t) in AFFECT else cognition)
                for t, head in self.heads.items()
            },
            h,
            gates,
        )


def make_model(data, arm, config, seed):
    torch.manual_seed(seed)
    model = Net(data.parts["train"]["x"].shape[1], arm, config)
    # Seed each target head independently, keeping its initialization paired across arms.
    for t, head in model.heads.items():
        torch.manual_seed(100000 + 100 * seed + int(t))
        head.reset_parameters()
    return model.to(data.device)


def class_counts(labels, part, tasks):
    counts = {}
    for t in tasks:
        if t == 5:
            continue
        onehot = F.one_hot(labels[t], COUNTS[t]).float()
        if t in AFFECT:
            onehot *= part["weight"][:, None]
        counts[t] = onehot.sum(0)
        if torch.any(counts[t] == 0):
            raise ValueError(f"Missing training class for transfer task {t}")
    return counts


def losses(output, labels, part, counts, config, validation=False):
    values = {}
    for t, z in output.items():
        y = labels[t]
        if t == 5:
            delta = z[:, 0] - y
            if validation or config.reg == "mae":
                value = delta.abs().mean()
            elif config.reg == "huber":
                value = F.huber_loss(z[:, 0], y)
            else:
                value = delta.square().mean()
        else:
            mode = "weighted" if validation else config.cls
            w = torch.ones_like(y, dtype=z.dtype)
            if t in AFFECT:
                w = part["weight"]
            count = counts[t]
            if mode == "weighted":
                w = w / count[y]
            if mode == "balanced":
                z = z + count.log()[None, :]
            value = (F.cross_entropy(z, y, reduction="none") * w).sum() / (
                w.sum() * math.log(COUNTS[t])
            )
        values[t] = value
    return values


def multipliers(config, epoch, epochs):
    fraction = (epoch - 1) / epochs
    if config.stage == "source_warmup":
        warm = min(fraction / 0.2, 1)
        return warm, 1 - warm + warm * config.aux
    if config.stage == "decay":
        return 1.0, config.aux * (1 - fraction)
    if config.stage == "target_first":
        return 1.0, config.aux if fraction >= 0.2 else 0.0
    if config.stage == "adapt":
        return (0.0, 1.0) if fraction < 0.2 else (1.0, 0.0)
    return 1.0, config.aux


def fit(data, arm, config, seed, epochs):
    group = (
        ("affect" if arm.auxiliary[0] in AFFECT else "cog") if arm.shuffle is not None else None
    )
    labels, donors = data.targets(group, arm.shuffle)
    train, val = (data.parts[k] for k in ("train", "val"))
    counts = class_counts(labels["train"], train, arm.tasks)
    model = make_model(data, arm, config, seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.decay)
    plateau = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=8)
    best_weights, history, best_epoch, best_score = None, [], None, float("inf")
    for epoch in range(1, epochs + 1):
        if config.schedule != "plateau":
            fraction = max(epoch - config.warmup - 1, 0) / max(1, epochs - config.warmup)
            multiplier = min(epoch / max(config.warmup, 1), 1)
            if config.schedule == "cosine":
                multiplier *= 0.1 + 0.9 * (1 + math.cos(math.pi * fraction)) / 2
            optimizer.param_groups[0]["lr"] = multiplier * config.lr
        torch.manual_seed(seed + 1000 * epoch)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        z, hidden, gates = model(train)
        l = losses(z, labels["train"], train, counts, config)
        target_loss = mean_loss(l, arm.target)
        source_loss = (
            torch.stack([l[t] for t in arm.auxiliary]).mean() if arm.auxiliary else None
        )
        wt, ws = multipliers(config, epoch, epochs)
        total = wt * target_loss if source_loss is None else wt * target_loss + ws * source_loss
        diag = {}
        if epoch in DIAGNOSTIC_EPOCHS:
            diag.update(
                target_loss=float(target_loss.detach()),
                hidden_norm=float(hidden.detach().norm(dim=1).mean()),
            )
            if gates is not None:
                diag["gate_mean"] = gates.detach().mean(0).cpu().tolist()
            if source_loss is not None:
                shared = tuple(model.shared.parameters())
                if shared:
                    gt, gs = (
                        torch.cat(
                            [
                                g.flatten()
                                for g in torch.autograd.grad(v, shared, retain_graph=True)
                            ]
                        )
                        for v in (target_loss, source_loss)
                    )
                    diag.update(
                        auxiliary_loss=float(source_loss.detach()),
                        target_gradient=float(gt.norm()),
                        auxiliary_gradient=float(gs.norm()),
                        cosine=float(F.cosine_similarity(gt, gs, dim=0)),
                    )
        total.backward()
        if config.stage == "adapt" and ws == 0 and config.depth > 1:
            first = model.shared[0]
            for parameter in first.parameters():
                parameter.grad = None
        if config.clip:
            nn.utils.clip_grad_norm_(model.parameters(), config.clip)
        optimizer.step()
        model.eval()
        with torch.no_grad():
            z, _, _ = model(val)
            vl = losses(
                {t: z[t] for t in arm.target},
                labels["val"],
                val,
                counts,
                config,
                validation=True,
            )
            score = float(mean_loss(vl, arm.target))
        if not math.isfinite(score):
            raise FloatingPointError(
                f"{arm.name} seed={seed} epoch={epoch}: nonfinite validation"
            )
        history.append(
            dict(
                loss=score,
                lr=optimizer.param_groups[0]["lr"],
                target_weight=wt,
                auxiliary_weight=ws if source_loss is not None else 0.0,
                **diag,
            )
        )
        if config.schedule == "plateau":
            plateau.step(score)
        if score < best_score:
            best_score, best_epoch = score, epoch
            best_weights = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_weights)
    return model, dict(
        arm=asdict(arm),
        config=asdict(config),
        seed=seed,
        epoch=best_epoch,
        score=best_score,
        parameters=sum(p.numel() for p in model.parameters()),
        history=history,
        donors=donors,
    )


def mean_loss(values, tasks):
    groups = [
        torch.stack([values[t] for t in family if t in tasks]).mean()
        for family in (AFFECT, COG)
        if any(t in tasks for t in family)
    ]
    return torch.stack(groups).mean()


def add_trials(data):
    ids = data.data["trial"]
    for part in data.parts.values():
        rows = part["rows"]
        trials, first, inverse, counts = np.unique(
            ids[rows], return_index=True, return_inverse=True, return_counts=True
        )
        w = np.bincount(inverse, weights=data.trial_weight[rows]).astype(np.float32)
        part.update(
            trials=trials,
            first=first,
            ti=data.tensor(inverse.astype(np.int64)),
            trial_counts=data.tensor(counts.astype(np.float32)),
            trial_weight=data.tensor(w),
        )


def pool_trials(x, part):
    z = x.new_zeros((len(part["trials"]), x.shape[1]))
    return z.index_add(0, part["ti"], x) / part["trial_counts"][:, None]


def arms():
    for arm in [*initial_arms(), *pair_arms()]:
        yield arm, arm.name
        if arm.auxiliary and arm.shuffle is None:
            for n in SHUFFLES:
                yield replace(arm, name=f"{arm.name}_matched_{n}", shuffle=n), arm.name
        if "_to_" in arm.name and arm.shuffle is None:
            yield replace(arm, name=arm.name + "_equal"), arm.name


def run(data, unit, method, seed, device, out, smoke=False):
    ids, ds = dataset(data, unit, device)
    add_trials(ds)
    arm, key = next((arm, key) for arm, key in arms() if arm.name == method)
    configs = settings("joint/transfer")
    config = Config(**configs["presets"][configs["folds"][unit][key]])
    if method.endswith("_equal"):
        config = replace(config, aux=1.0, stage="constant")
    model, receipt = fit(ds, arm, config, seed, 1 if smoke else EPOCHS)
    model.eval()
    with torch.no_grad():
        logits, _, _ = model(ds.parts["test"])
        pred = {
            f"p{k}": (
                (logits[k][:, 0] * ds.mmse_scale + ds.mmse_center).clamp(0, 30)
                if k == 5
                else logits[k].softmax(1)
            )
            .cpu()
            .numpy()
            for k in arm.target
        }
    receipt.pop("donors")
    return save_predictions(ds, ids, pred, out, receipt)
