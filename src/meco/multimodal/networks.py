"""Joint representations and temporal fusion layers."""

from itertools import combinations

import torch
from torch import nn
from torch.nn import functional as F


class Attention(nn.Module):
    """Generate joint, unconstrained weights, as in MERBench attention.py."""

    def __init__(self, dims, classes, hidden=64):
        super().__init__()
        self.encoders = nn.ModuleList(
            nn.Sequential(nn.Linear(d, hidden), nn.GELU()) for d in dims
        )
        self.weights = nn.Sequential(
            nn.Linear(len(dims) * hidden, hidden), nn.GELU(), nn.Linear(hidden, len(dims))
        )
        self.classifier = nn.Linear(hidden, classes)

    def forward(self, parts):
        vectors = [encoder(x) for encoder, x in zip(self.encoders, parts)]
        weights = self.weights(torch.cat(vectors, dim=-1))
        fused = (torch.stack(vectors, dim=1) * weights.unsqueeze(-1)).sum(dim=1)
        return self.classifier(fused)


class LMF(nn.Module):
    """Multiply modality factors and learn the aggregation across ranks."""

    def __init__(self, dims, classes, hidden=64, rank=4, dropout=0.0):
        super().__init__()
        self.encoders = nn.ModuleList(
            nn.Sequential(nn.Linear(d, hidden), nn.GELU(), nn.Dropout(dropout)) for d in dims
        )
        self.factors = nn.ParameterList(
            nn.Parameter(torch.empty(rank, hidden + 1, hidden)) for _ in dims
        )
        # Start at the fixed-rank mean so the comparator differs in learned aggregation.
        self.rank_weights = nn.Parameter(torch.full((1, rank), 1.0 / rank))
        self.bias = nn.Parameter(torch.zeros(hidden))
        for tensor in self.factors:
            nn.init.xavier_normal_(tensor)
        self.classifier = nn.Linear(hidden, classes)

    def forward(self, parts):
        terms = []
        for encoder, factor, x in zip(self.encoders, self.factors, parts):
            h = encoder(x)
            augmented = torch.cat([torch.ones_like(h[:, :1]), h], dim=-1)
            terms.append(torch.einsum("bi,rih->brh", augmented, factor))
        product = torch.stack(terms).prod(dim=0)
        fused = (product * self.rank_weights.unsqueeze(-1)).sum(dim=1) + self.bias
        return self.classifier(fused)


class MulT(nn.Module):
    """Compact MulT adaptation for genuine temporal tokens.

    Pass [batch, time, dim] for each stream. This reference expects unpadded,
    temporally ordered tensors and allows distinct sequence lengths per stream.
    """

    def __init__(self, dims, classes, hidden=64, heads=2, ff_dim=128, dropout=0.2):
        super().__init__()
        self.projections = nn.ModuleList(nn.Linear(d, hidden) for d in dims)
        self.cross = nn.ModuleDict(
            {
                f"{i}_{j}": nn.MultiheadAttention(
                    hidden, heads, dropout=dropout, batch_first=True
                )
                for i in range(len(dims))
                for j in range(len(dims))
                if i != j
            }
        )
        memory_width = hidden * max(1, len(dims) - 1)
        self.memory = nn.ModuleList(
            nn.TransformerEncoderLayer(memory_width, heads, ff_dim, dropout, batch_first=True)
            for _ in dims
        )
        self.classifier = nn.Linear(len(dims) * memory_width, classes)

    def forward(self, parts):
        if any(x.ndim != 3 or x.shape[1] < 2 for x in parts):
            raise ValueError("MulT needs multiple real temporal tokens per stream")
        tokens = []
        for proj, x in zip(self.projections, parts):
            h = proj(x)
            positions = torch.arange(h.shape[1], device=h.device, dtype=h.dtype)
            scales = 10000 ** (
                -torch.arange(0, h.shape[-1], 2, device=h.device, dtype=h.dtype) / h.shape[-1]
            )
            angles = positions[:, None] * scales
            encoding = torch.stack([angles.sin(), angles.cos()], dim=-1).flatten(-2)
            tokens.append(h + encoding[:, : h.shape[-1]])
        summaries = []
        for i, q in enumerate(tokens):
            directions = [
                q + self.cross[f"{i}_{j}"](q, kv, kv, need_weights=False)[0]
                for j, kv in enumerate(tokens)
                if i != j
            ]
            summaries.append(
                self.memory[i](torch.cat(directions, dim=-1) if directions else q)[:, -1]
            )
        return self.classifier(torch.cat(summaries, dim=-1))


class MISA(nn.Module):
    """Shared/private MISA on frozen vectors with CMD, difference and reconstruction losses."""

    def __init__(self, dims, classes, hidden, heads, dropout, private_indices=None):
        super().__init__()
        self.private_indices = (
            tuple(range(len(dims))) if private_indices is None else private_indices
        )
        self.project = nn.ModuleList(
            nn.Sequential(nn.Linear(d, hidden), nn.GELU(), nn.LayerNorm(hidden)) for d in dims
        )
        self.private = nn.ModuleList(
            nn.Sequential(nn.Linear(hidden, hidden), nn.Sigmoid()) for _ in dims
        )
        self.shared = nn.Sequential(nn.Linear(hidden, hidden), nn.Sigmoid())
        self.reconstruct = nn.ModuleList(nn.Linear(hidden, hidden) for _ in dims)
        self.fusion = nn.TransformerEncoderLayer(
            hidden, heads, 2 * hidden, dropout, batch_first=True
        )
        self.classify = nn.Sequential(
            nn.Linear(2 * len(dims) * hidden, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, classes),
        )

    @staticmethod
    def difference(x, y):
        x, y = x - x.mean(0), y - y.mean(0)
        x = x / (x.norm(dim=1, keepdim=True).detach() + 1e-6)
        y = y / (y.norm(dim=1, keepdim=True).detach() + 1e-6)
        return (x.T @ y).square().mean()

    @staticmethod
    def cmd(x, y):
        a, b = x - x.mean(0), y - y.mean(0)
        return (x.mean(0) - y.mean(0)).norm() + sum(
            (a.pow(k).mean(0) - b.pow(k).mean(0)).norm() for k in range(2, 6)
        )

    def representations(self, parts):
        projected = [project(x) for project, x in zip(self.project, parts)]
        shared = [self.shared(x) for x in projected]
        private = [branch(x) for branch, x in zip(self.private, projected)]
        return projected, shared, private

    def predict(self, shared, private):
        active = [*shared, *(private[i] for i in self.private_indices)]
        tokens = list(self.fusion(torch.stack(active, dim=1)).unbind(1))
        slots = dict(zip(self.private_indices, tokens[len(shared) :]))
        empty = torch.zeros_like(tokens[0])
        private_slots = [slots.get(i, empty) for i in range(len(private))]
        return self.classify(torch.cat(tokens[: len(shared)] + private_slots, dim=1))

    def forward(self, parts):
        _, shared, private = self.representations(parts)
        return self.predict(shared, private)

    def training_forward(self, parts):
        projected, shared, private = self.representations(parts)
        n = len(parts)
        similarity = sum(self.cmd(a, b) for a, b in combinations(shared, 2)) / (n * (n - 1) / 2)
        difference = sum(self.difference(a, b) for a, b in zip(shared, private))
        difference += sum(self.difference(a, b) for a, b in combinations(private, 2))
        reconstruction = (
            sum(
                F.mse_loss(layer(a + b), target)
                for layer, a, b, target in zip(self.reconstruct, shared, private, projected)
            )
            / n
        )
        return self.predict(shared, private), similarity + 0.3 * difference + reconstruction


class MFN(nn.Module):
    """Modality-specific LSTM cells, delta-memory attention and gated shared memory."""

    def __init__(self, dims, classes, hidden, dropout):
        super().__init__()
        self.hidden = hidden
        self.lstm = nn.ModuleList(nn.LSTMCell(dim, hidden) for dim in dims)
        state_width = len(dims) * hidden

        def mlp(in_dim, out_dim):
            return nn.Sequential(
                nn.Linear(in_dim, hidden),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden, out_dim),
            )

        self.attention = mlp(2 * state_width, 2 * state_width)
        self.candidate = mlp(2 * state_width, hidden)
        self.gates = nn.ModuleList(mlp(2 * state_width + hidden, hidden) for _ in range(2))
        self.classify = mlp(state_width + hidden, classes)

    def forward(self, parts):
        steps = parts[0].shape[1]
        if steps < 2 or any(part.ndim != 3 or part.shape[1] != steps for part in parts):
            raise ValueError("MFN needs at least two common time steps across all streams")
        zero = parts[0].new_zeros((len(parts[0]), self.hidden))
        states = [(zero, zero) for _ in parts]
        memory = zero
        for step in range(steps):
            previous = [cell for _, cell in states]
            states = [
                lstm(x[:, step], state) for lstm, x, state in zip(self.lstm, parts, states)
            ]
            delta = torch.cat(previous + [cell for _, cell in states], dim=1)
            attended = self.attention(delta).softmax(dim=1) * delta
            gate_input = torch.cat((attended, memory), dim=1)
            keep, write = [gate(gate_input).sigmoid() for gate in self.gates]
            memory = keep * memory + write * self.candidate(attended).tanh()
        return self.classify(torch.cat([state for state, _ in states] + [memory], dim=1))


class Fusion(nn.Module):
    def __init__(self, method, dimensions, outputs, config):
        super().__init__()
        self.method = method
        h, n, dropout = config["projection_dim"], len(dimensions), config["dropout"]
        if method == "early_mlp":
            # Match the Transformer parameter scale, without cross-stream token interaction.
            attention_parameters = (
                sum((d + 1) * h for d in dimensions)
                + n * h
                + 4 * h * h
                + 4 * h
                + 2 * h * config["transformer_ff_dim"]
                + config["transformer_ff_dim"]
                + 5 * h
                + (h + 1) * outputs
            )
            width = max(
                16,
                int(
                    round(
                        (attention_parameters - outputs) / (sum(dimensions) + outputs + 1) / 16
                    )
                )
                * 16,
            )
            self.net = nn.Sequential(
                nn.Linear(sum(dimensions), width),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(width, outputs),
            )
            self.hidden_width = width
            return
        self.projections = nn.ModuleList(
            nn.Sequential(nn.Linear(d, h), nn.GELU(), nn.Dropout(dropout)) for d in dimensions
        )
        if method == "middle_gate":
            self.gates = nn.ModuleList(nn.Linear(h, 1) for _ in dimensions)
        elif method == "middle_low_rank":
            self.factors = nn.ParameterList(
                nn.Parameter(torch.empty(config["low_rank"], h + 1, h)) for _ in dimensions
            )
            for parameter in self.factors:
                nn.init.xavier_normal_(parameter)
        elif method == "middle_transformer":
            self.identities = nn.Parameter(torch.zeros(1, n, h))
            nn.init.normal_(self.identities, std=0.02)
            layer = nn.TransformerEncoderLayer(
                h,
                config["transformer_heads"],
                config["transformer_ff_dim"],
                dropout,
                activation="gelu",
                batch_first=True,
            )
            self.interaction = nn.TransformerEncoder(layer, config["transformer_layers"])
        else:
            raise ValueError(f"unknown neural fusion: {method}")
        self.head = nn.Linear(h, outputs)

    def forward(self, parts):
        if self.method == "early_mlp":
            return self.net(torch.cat(parts, dim=1))
        projected = [layer(x) for layer, x in zip(self.projections, parts)]
        if self.method == "middle_gate":
            weights = torch.softmax(
                torch.cat([gate(x) for gate, x in zip(self.gates, projected)], dim=1), dim=1
            )
            fused = (torch.stack(projected, dim=1) * weights.unsqueeze(-1)).sum(1)
        elif self.method == "middle_low_rank":
            product = None
            for x, factor in zip(projected, self.factors):
                augmented = torch.cat((torch.ones_like(x[:, :1]), x), dim=1)
                term = torch.einsum("bi,rih->brh", augmented, factor)
                product = term if product is None else product * term
            fused = product.mean(1)
        else:
            tokens = torch.stack(projected, dim=1) + self.identities
            fused = self.interaction(tokens).mean(1)
        return self.head(fused)
