"""Source and target feature alignment for unsupervised domain adaptation."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class TemporalEncoder(nn.Module):
    """Segment ECG into twenty patches and preserve EEG/video token order."""

    def __init__(self, stream, features, classes):
        super().__init__()
        self.ecg = stream == "ECG"
        tokens = {"Video": 16, "EEG": 4, "ECG": 20}[stream]
        width = 64 if stream == "Video" else 32
        self.project = nn.Linear(50 if self.ecg else features, width)
        self.position = nn.Parameter(torch.zeros(1, tokens, width))
        layer = nn.TransformerEncoderLayer(width, 4, 2 * width, 0.1, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, 2 if stream == "Video" else 1)
        self.head = nn.Linear(width, classes)

    def forward(self, x):
        if self.ecg:
            x = x.reshape(-1, 20, 50)
        return self.head(self.encoder(self.project(x) + self.position).mean(1))


class Reverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, strength):
        ctx.strength = strength
        return x.view_as(x)

    @staticmethod
    def backward(ctx, gradient):
        return -ctx.strength * gradient, None


class Model(nn.Module):
    def __init__(self, stream, family, shape, classes, width=64):
        super().__init__()
        self.stream, self.family = stream, family
        if family == "DL":
            self.encoder = TemporalEncoder(stream, shape[-1], classes)
            width = 64 if stream == "Video" else 32
            self.classifier = self.encoder.head
            self.encoder.head = nn.Identity()
        else:
            self.encoder = nn.Sequential(
                nn.Linear(shape[-1], width),
                nn.ReLU(),
                nn.Dropout(0.1),
                nn.Linear(width, width),
                nn.ReLU(),
            )
            self.classifier = nn.Linear(width, classes)
        self.discriminator = nn.Sequential(nn.Linear(width, 64), nn.ReLU(), nn.Linear(64, 2))

    def forward(self, x):
        features = self.encoder(x)
        return features, self.classifier(features)


def gaussian(features, scales=(0.25, 0.5, 1.0, 2.0, 4.0), fixed=None):
    squared = (
        features.square().sum(1)[:, None]
        + features.square().sum(1)[None, :]
        - 2 * features @ features.T
    ).clamp_min(0)
    n = len(features)
    bandwidth = squared.detach().sum() / max(n * (n - 1), 1) if fixed is None else fixed
    bandwidth = torch.as_tensor(bandwidth, device=features.device).clamp_min(1e-8)
    return sum(torch.exp(-squared / (bandwidth * scale)) for scale in scales)


def mmd(kernel, n):
    return kernel[:n, :n].mean() + kernel[n:, n:].mean() - 2 * kernel[:n, n:].mean()


def local_discrepancy(kernel, source_y, target_y, classes):
    n = len(source_y)
    a = F.one_hot(source_y, classes).to(kernel.dtype)
    b = F.one_hot(target_y, classes).to(kernel.dtype)
    # Unrepresented classes have zero contribution, as in the released implementation.
    a = a / a.sum(0, keepdim=True).clamp_min(1)
    b = b / b.sum(0, keepdim=True).clamp_min(1)
    ss = torch.diag(a.T @ kernel[:n, :n] @ a)
    tt = torch.diag(b.T @ kernel[n:, n:] @ b)
    cross = a.T @ kernel[:n, n:] @ b
    pair = ss[:, None] + tt[None, :] - 2 * cross
    intra = pair.diag().mean()
    off_diagonal = ~torch.eye(classes, dtype=torch.bool, device=kernel.device)
    return intra - pair[off_diagonal].mean()


def adaptation_loss(
    method,
    model,
    source_f,
    source_logits,
    source_y,
    target_f,
    target_logits,
    progress,
    epoch,
    max_epochs,
    confidence=0.6,
):
    if method == "Source-only":
        return source_f.sum() * 0
    if method == "DANN":
        coefficient = 2 / (1 + math.exp(-10 * progress)) - 1
        features = torch.cat([source_f, target_f])
        labels = torch.cat(
            [
                torch.zeros(len(source_f), dtype=torch.long, device=features.device),
                torch.ones(len(target_f), dtype=torch.long, device=features.device),
            ]
        )
        return F.cross_entropy(
            model.discriminator(Reverse.apply(features, coefficient)), labels
        )
    n = len(source_f)
    kernel = gaussian(torch.cat([source_f, target_f]))
    if method == "JAN":
        probability = torch.cat([source_logits.softmax(1), target_logits.softmax(1)])
        # Joint feature/prediction RKHS kernel; gradients reach both layers.
        prediction_kernel = gaussian(probability, scales=(1.0,), fixed=0.92**2 * 2)
        return mmd(kernel * prediction_kernel, n)
    if method == "UDDA":
        global_loss = mmd(kernel, n)
        target_probability, pseudo = target_logits.detach().softmax(1).max(1)
        confident = target_probability >= confidence
        if not confident.any():
            return global_loss
        local_kernel = gaussian(torch.cat([source_f, target_f[confident]]))
        local_loss = local_discrepancy(
            local_kernel, source_y, pseudo[confident], source_logits.shape[1]
        )
        # Scale the original epoch-100 coarse-to-fine transition to the declared budget.
        transition = min(max(epoch - max_epochs / 6, -50), 50)
        weight = 1 / (1 + math.exp(-transition))
        return (1 - weight) * global_loss + weight * local_loss
    raise ValueError(method)
