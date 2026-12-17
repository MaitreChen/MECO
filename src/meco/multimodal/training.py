"""Validation selection and context-aware fusion training."""

import json
import random

import numpy as np
import torch
from torch.nn import functional as F

from .networks import LMF, MFN, MISA, Attention, Fusion, MulT

COMBOS = dict(V="V", E="E", C="C", VE="EV", VC="CV", EC="EC", VEC="ECV")
TEMPORAL = {"mult", "mfn", "temporal_video"}
PRIMARY = ("lmf", "misa", "mult", "mfn")
MISA_CONTROLS = ("misa_shared", "misa_video_private")
BASELINES = ("early_mlp", "middle_gate", "middle_transformer", "middle_low_rank")
METHODS = (*PRIMARY, *BASELINES, "attention", *MISA_CONTROLS)
CONTEXT = 3


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)


def infer(model, parts, batch_size):
    model.eval()
    with torch.no_grad():
        return (
            torch.cat(
                [
                    model([x[i : i + batch_size] for x in parts])
                    for i in range(0, len(parts[0]), batch_size)
                ]
            )
            .cpu()
            .numpy()
        )


def temporal_rows(ids, roles):
    """Use real contiguous windows through the anchor, within one trial and one split role."""
    lookup = {}
    keys = []
    for sample in ids:
        trial, window = str(sample).rsplit("/window_", 1)
        keys.append((trial, int(window)))
    for row, key in enumerate(keys):
        if key in lookup:
            raise ValueError(f"Duplicate window key: {key}")
        lookup[key] = row
    contexts = []
    for anchor, (trial, window) in enumerate(keys):
        rows = [
            lookup.get((trial, window - offset), -1) for offset in range(CONTEXT - 1, -1, -1)
        ]
        if min(rows) >= 0 and all(roles[row] == roles[anchor] for row in rows):
            contexts.append(rows)
    return np.asarray(contexts, dtype=np.int32).reshape(-1, CONTEXT)


def build(method, dims, classes, config):
    if method in BASELINES:
        return Fusion(method, dims, classes, config)
    hidden, dropout, heads = (
        config[key] for key in ("projection_dim", "dropout", "transformer_heads")
    )
    if method == "lmf":
        return LMF(dims, classes, hidden, config["low_rank"], dropout)
    if method in ("mult", "temporal_video"):
        return MulT(dims, classes, hidden, heads, config["transformer_ff_dim"], dropout)
    if method == "misa" or method in MISA_CONTROLS:
        # COMBOS places video last in every combination that includes it.
        private = {"misa_shared": (), "misa_video_private": (len(dims) - 1,)}.get(method)
        return MISA(dims, classes, hidden, heads, dropout, private_indices=private)
    if method == "mfn":
        return MFN(dims, classes, hidden, dropout)
    if method == "attention":
        return Attention(dims, classes, hidden)
    raise ValueError(f"Unknown method: {method}")


def validation(y, subjects, classes, binary):
    masks = [
        np.flatnonzero((subjects == subject) & (y == label))
        for subject in np.unique(subjects)
        for label in np.unique(y[subjects == subject])
    ]
    groups = [np.flatnonzero(subjects == subject) for subject in np.unique(subjects)]
    class_count = np.array([len(np.unique(y[group])) for group in groups])
    if not masks or len(classes) < 2:
        raise ValueError("Training/validation has insufficient class support")
    weights = np.repeat(1 / (len(groups) * class_count), class_count)
    use_nll = binary and not np.all(class_count == 2)

    def score(logits):
        pred = classes[logits.argmax(1)]
        correct = pred == y
        ix = classes.searchsorted(y)
        present = (ix < len(classes)) & (classes[np.minimum(ix, len(classes) - 1)] == y)
        raw = logits.astype(np.float64)
        raw -= raw.max(axis=1, keepdims=True)
        log_probability = raw - np.log(np.exp(raw).sum(axis=1, keepdims=True))
        nll = np.full(len(y), -np.log(np.finfo(np.float64).eps))
        nll[present] = np.minimum(
            -log_probability[np.flatnonzero(present), ix[present]], nll[present]
        )
        value = (
            -np.mean([nll[g].mean() for g in groups])
            if use_nll
            else weights @ [correct[mask].mean() for mask in masks]
        )
        return float(value), float(nll.mean())

    return score


def fit(method, parts, y, roles, subjects, seed, config, out, smoke=False, device="cuda:0"):
    tr, va = (np.flatnonzero(roles == role) for role in ("train", "val"))
    binary = "min_epochs" in config
    classes = np.array([0, 1]) if binary else np.unique(y[tr])
    score = validation(y[va], subjects[va], classes, binary)
    if len(np.unique(y[tr])) < 2:
        raise ValueError("Training needs at least two classes")
    arrays = [torch.as_tensor(part, dtype=torch.float32, device=device) for part in parts]
    targets = torch.as_tensor(classes.searchsorted(y[tr]), dtype=torch.long, device=device)
    train = [part[tr] for part in arrays]
    valid = [part[va] for part in arrays]
    trials, best_state, best_key = [], None, None
    batch_size = config["batch_size"]
    max_epochs = 1 if smoke else config["max_epochs"]
    for lr in config["learning_rates"][:1] if smoke else config["learning_rates"]:
        seed_everything(seed)
        model = build(method, [part.shape[-1] for part in parts], len(classes), config).to(
            device
        )
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=lr, weight_decay=config["weight_decay"]
        )
        if binary:
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, factor=0.5, patience=10, min_lr=1e-6
            )
        checkpoint_key, state, best_score, stale = None, None, -np.inf, 0
        losses, ready = [], False
        with (out / f"lr_{lr}_epochs.jsonl").open("w", encoding="utf-8", buffering=1) as log:
            for epoch in range(1, max_epochs + 1):
                model.train()
                order = (
                    np.random.permutation(len(tr))
                    if binary
                    else torch.randperm(len(tr), device=device)
                )
                order = torch.as_tensor(order, dtype=torch.long, device=device)
                totals = torch.zeros(2, device=device)
                for batch in order.split(batch_size):
                    optimizer.zero_grad(set_to_none=True)
                    inputs = [part[batch] for part in train]
                    logits, aux = (
                        model.training_forward(inputs)
                        if isinstance(model, MISA)
                        else (model(inputs), 0.0)
                    )
                    ce = F.cross_entropy(logits, targets[batch])
                    loss = ce + aux
                    if not torch.isfinite(loss):
                        raise ValueError("Nonfinite training loss")
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                    optimizer.step()
                    totals[0] += ce.detach() * len(batch)
                    totals[1] += loss.detach() * len(batch)
                train_ce, train_loss = (totals / len(tr)).cpu().tolist()
                losses.append(train_loss)
                value, nll = score(infer(model, valid, batch_size))
                key = (value, -nll) if binary else (value,)
                if checkpoint_key is None or key > checkpoint_key:
                    checkpoint_key, selected_epoch = key, epoch
                    state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                if value > best_score + (config["min_delta"] if binary else 0.0):
                    best_score, stale = value, 0
                else:
                    stale += 1
                log.write(
                    json.dumps(
                        dict(
                            epoch=epoch,
                            train_loss=train_loss,
                            cross_entropy=train_ce,
                            validation_score=value,
                            validation_nll=nll,
                            learning_rate=optimizer.param_groups[0]["lr"],
                        )
                    )
                    + "\n"
                )
                ready = stale >= config["patience"]
                if binary:
                    scheduler.step(nll)
                    window = config["plateau_window"]
                    plateau = False
                    if len(losses) >= 2 * window:
                        prev, current = np.mean(losses[-2 * window : -window]), np.mean(
                            losses[-window:]
                        )
                        plateau = (prev - current) / max(prev, 1e-12) <= config[
                            "plateau_relative_tolerance"
                        ]
                    ready &= epoch >= config["min_epochs"] and (
                        plateau or train_loss <= config["fitted_loss"]
                    )
                if ready:
                    break
        trials.append(
            dict(
                learning_rate=lr,
                epochs=epoch,
                selected_epoch=selected_epoch,
                validation_key=checkpoint_key,
                converged=ready,
            )
        )
        candidate_key = checkpoint_key if binary else (*checkpoint_key, -lr)
        if best_key is None or candidate_key > best_key:
            best_key, best_state, chosen = candidate_key, state, trials[-1]
    if binary and not smoke and not all(trial["converged"] for trial in trials):
        (out / "budget_review.json").write_text(json.dumps(trials, indent=2), encoding="utf-8")
        raise RuntimeError("Binary training reached the epoch limit before both plateaus")
    model.load_state_dict(best_state)
    logits = infer(model, arrays, batch_size).astype(np.float64)
    exp = np.exp(logits - logits.max(1, keepdims=True))
    probability = exp / exp.sum(1, keepdims=True)
    return (
        probability,
        classes,
        dict(
            selected=chosen,
            trials=trials,
            parameters=sum(p.numel() for p in model.parameters()),
        ),
    )
