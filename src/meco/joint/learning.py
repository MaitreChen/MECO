"""Task heads, sharing strategies and gradient updates for joint learning."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

COUNTS = (3, 5, 2, 2, 2, 1)
AFFECT, COG = tuple(range(4)), (4, 5)
JOINT = AFFECT + COG
SPEC = dict(width=64, dropout=0.2, lr=3e-4, decay=1e-4, max_epoch=200, patience=20)


class Model(nn.Module):
    def __init__(self, features, tasks, partial):
        super().__init__()
        width = SPEC["width"]

        def layer(inputs):
            return nn.Sequential(
                nn.Linear(inputs, width), nn.ReLU(), nn.Dropout(SPEC["dropout"])
            )

        self.first = layer(features)
        self.second = layer(width)
        self.cognitive = layer(width) if partial else None
        self.heads = nn.ModuleDict({str(t): nn.Linear(width, COUNTS[t]) for t in tasks})

    def forward(self, part):
        hidden = self.first(part["x"])
        shared = self.second(hidden)
        cog = shared if self.cognitive is None else self.cognitive(hidden)
        pooled = part["pooling"] @ cog if any(int(t) >= 4 for t in self.heads) else None
        return {
            int(t): head(shared if int(t) < 4 else pooled) for t, head in self.heads.items()
        }


class Fit:
    def __init__(self, data, tasks, partial, seed, group=None, permutation=None):
        self.tasks = tasks
        self.labels, self.permutation = data.targets(group, permutation)
        self.parts = data.parts
        self.center, self.scale = data.mmse_center, data.mmse_scale
        self.data = data
        self.seed = seed
        torch.manual_seed(seed)
        self.model = Model(self.parts["train"]["x"].shape[1], tasks, partial).to(data.device)
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=SPEC["lr"], weight_decay=SPEC["decay"]
        )
        self.class_weights = {}
        self.baseline = {}
        for t in tasks:
            y = self.labels["train"][t]
            if t == 5:
                self.baseline[t] = float((y - y.mean()).square().mean())
                continue
            one_hot = F.one_hot(y, COUNTS[t]).float()
            if t < 4:
                one_hot *= self.parts["train"]["weight"][:, None]
            count = one_hot.sum(0)
            if torch.any(count == 0):
                raise ValueError(f"Missing training class for task {t} in fold {data.fold}")
            self.class_weights[t] = count.reciprocal() / count.reciprocal().mean()
            self.baseline[t] = np.log(COUNTS[t])

    def domain_losses(self, split, normalize=False):
        part = self.parts[split]
        losses = {}
        for task, pred in self.model(part).items():
            y = self.labels[split][task]
            if task == 5:
                loss = (pred[:, 0] - y).square().mean()
            else:
                weight = self.class_weights[task][y]
                if task in AFFECT:
                    weight = weight * part["weight"]
                loss = (
                    F.cross_entropy(pred, y, reduction="none") * weight
                ).sum() / weight.sum()
            losses[task] = loss / self.baseline[task] if normalize else loss
        return torch.stack(
            [
                torch.stack([losses[t] for t in family if t in losses]).mean()
                for family in (AFFECT, COG)
                if any(t in losses for t in family)
            ]
        )

    @torch.no_grad()
    def val(self):
        self.model.eval()
        value = float(self.domain_losses("val", normalize=True).mean())
        if not np.isfinite(value):
            raise FloatingPointError("Nonfinite joint validation loss")
        return value


class GatedModel(Model):
    """Two second-layer experts and one input-dependent gate per task domain."""

    def __init__(self, features):
        super().__init__(features, JOINT, partial=True)
        self.gates = nn.ModuleList([nn.Linear(SPEC["width"], 1) for _ in range(2)])

    def forward(self, part):
        hidden = self.first(part["x"])
        a, b = self.second(hidden), self.cognitive(hidden)
        affect_gate, cog_gate = [head(hidden).sigmoid() for head in self.gates]
        affect = affect_gate * a + (1 - affect_gate) * b
        cog = part["pooling"] @ (cog_gate * a + (1 - cog_gate) * b)
        return {int(t): h(affect if int(t) < 4 else cog) for t, h in self.heads.items()}


JOINT_STRATEGIES = ("uncertainty", "gradnorm", "cagrad", "cross_stitch", "ple")


def layer(a, b):
    return nn.Sequential(nn.Linear(a, b), nn.ReLU(), nn.Dropout(SPEC["dropout"]))


class Routed(nn.Module):
    def __init__(self, dimension, mode):
        super().__init__()
        self.mode = mode
        width = SPEC["width"]
        if mode == "cross_stitch":
            # Split the channel budget between the two domain streams.
            width //= 2
            self.first = nn.ModuleList([layer(dimension, width) for _ in range(2)])
            self.second = nn.ModuleList([layer(width, width) for _ in range(2)])
            self.mix = nn.Parameter(torch.tensor([[[0.9, 0.1], [0.1, 0.9]]] * 2))
        else:
            self.first = layer(dimension, width)
            self.experts = nn.ModuleList([layer(width, width) for _ in range(3)])
            self.gates = nn.ModuleList([nn.Linear(width, 2) for _ in range(2)])
        self.heads = nn.ModuleList([nn.Linear(width, n) for n in COUNTS])

    def forward(self, part):
        x = part["x"]
        if self.mode == "cross_stitch":
            a, b = [m(x) for m in self.first]
            w, v = self.mix
            a, b = [m(w[i, 0] * a + w[i, 1] * b) for i, m in enumerate(self.second)]
            affect, cog = [v[i, 0] * a + v[i, 1] * b for i in range(2)]
        else:
            x = self.first(x)
            shared, a, b = [expert(x) for expert in self.experts]
            gate_a, gate_b = [gate(x).softmax(-1) for gate in self.gates]
            affect = shared * gate_a[:, :1] + a * gate_a[:, 1:]
            cog = shared * gate_b[:, :1] + b * gate_b[:, 1:]
        cog = part["pooling"] @ cog
        return {t: m(affect if t in AFFECT else cog) for t, m in enumerate(self.heads)}


class Trainer(Fit):
    def __init__(self, data, tasks, mode, seed):
        super().__init__(data, tasks, mode == "partial", seed)
        self.method = mode
        if mode == "gated":
            torch.manual_seed(seed)
            self.model = GatedModel(self.parts["train"]["x"].shape[1]).to(data.device)
            self.optimizer = torch.optim.AdamW(
                self.model.parameters(), lr=SPEC["lr"], weight_decay=SPEC["decay"]
            )
        if mode in ("cross_stitch", "ple"):
            torch.manual_seed(seed)
            self.model = Routed(self.parts["train"]["x"].shape[1], mode).to(data.device)
            self.optimizer = torch.optim.AdamW(
                self.model.parameters(), lr=SPEC["lr"], weight_decay=SPEC["decay"]
            )
        if mode in ("gradnorm", "uncertainty"):
            self.weights = nn.Parameter(torch.zeros(2, device=data.device))
            self.weight_optim = torch.optim.Adam([self.weights], lr=1e-2)
        self.initial = None

    def step(self, epoch):
        torch.manual_seed(self.seed + 1000 * epoch)
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        normalize = self.method in ("uncertainty", "gradnorm", "cagrad", "normalized_full")
        domains = self.domain_losses("train", normalize)
        if self.method == "pcgrad":
            self.project_conflicts(*domains)
        elif not normalize or self.method == "normalized_full":
            domains.mean().backward()
        elif self.method == "uncertainty":
            self.weight_optim.zero_grad(set_to_none=True)
            # Domain-level uncertainty-style weighting on normalized mixed losses.
            (torch.exp(-self.weights) * domains + self.weights).mean().backward()
            self.weight_optim.step()
        elif self.method == "gradnorm":
            shared = [self.model.second[0].weight]
            base = torch.stack(
                [
                    torch.autograd.grad(d, shared, retain_graph=True)[0].detach().norm()
                    for d in domains
                ]
            )
            if self.initial is None:
                self.initial = domains.detach().clamp_min(1e-8)
            relative = domains.detach() / self.initial
            relative /= relative.mean()
            w = self.weights.softmax(0)
            norm = w * base
            target = norm.detach().mean() * relative.sqrt()
            self.weight_optim.zero_grad(set_to_none=True)
            (norm - target).abs().sum().backward()
            self.weight_optim.step()
            (w.detach() * domains).sum().backward()
        else:
            shared = list(self.model.first.parameters()) + list(self.model.second.parameters())
            ga, gc = [torch.autograd.grad(d, shared, retain_graph=True) for d in domains]
            aa, cc = [sum(g.square().sum() for g in seq) for seq in (ga, gc)]
            ac = sum((a * c).sum() for a, c in zip(ga, gc))
            # Solve the two-domain convex objective over the simplex by a fixed 101-point grid.
            w = torch.linspace(0, 1, 101, device=domains.device)
            radius = 0.4 * ((aa + 2 * ac + cc).clamp_min(0).sqrt() / 2)
            norm = (
                (w.square() * aa + 2 * w * (1 - w) * ac + (1 - w).square() * cc)
                .clamp_min(1e-16)
                .sqrt()
            )
            objective = (w * (aa + ac) + (1 - w) * (ac + cc)) / 2 + radius * norm
            i = objective.argmin()
            correction = radius / norm[i]
            domains.mean().backward()
            for p, a, c in zip(shared, ga, gc):
                p.grad = ((a + c) / 2 + correction * (w[i] * a + (1 - w[i]) * c)) / 1.16
        self.optimizer.step()

    def project_conflicts(self, affect, cognition):
        """Project conflicting gradients only on parameters shared by both heads."""
        shared = list(self.model.first.parameters()) + list(self.model.second.parameters())
        ga = torch.autograd.grad(affect, shared, retain_graph=True)
        gc = torch.autograd.grad(cognition, shared, retain_graph=True)
        conflict = sum((a * c).sum() for a, c in zip(ga, gc)).clamp_max(0)
        a2 = sum(a.square().sum() for a in ga).clamp_min(1e-15)
        c2 = sum(c.square().sum() for c in gc).clamp_min(1e-15)
        (0.5 * affect + 0.5 * cognition).backward()
        for parameter, a, c in zip(shared, ga, gc):
            parameter.grad = 0.5 * (a - conflict / c2 * c) + 0.5 * (c - conflict / a2 * a)


def settings():
    for t in JOINT:
        yield f"single_{t}", (t,), "full"
    yield "within_affect", AFFECT, "full"
    yield "within_cog", COG, "full"
    for m in ("full", "partial", "pcgrad", "gated", *JOINT_STRATEGIES):
        yield m, JOINT, m
    yield "normalized_full", JOINT, "normalized_full"
