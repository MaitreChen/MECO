"""Transductive P3 training. Target outcomes are loaded only after training."""

import hashlib
import json
import time
import warnings

import numpy as np
import torch
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, log_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler
from torch.nn import functional as F

from ..data import settings
from .alignment import Model, adaptation_loss


def metrics(y, p):
    classes = p.shape[1]
    if not np.isfinite(p).all() or not np.allclose(p.sum(1), 1, atol=1e-5):
        raise ValueError("Invalid validation probabilities")
    prediction = p.argmax(1)
    cm = confusion_matrix(y, prediction, labels=np.arange(classes))
    present = cm.sum(1) > 0
    recalls = np.divide(
        cm.diagonal(), cm.sum(1), out=np.zeros(classes, dtype=float), where=present
    )
    result = dict(
        acc=float((y == prediction).mean()),
        uar=float(recalls[present].mean()) if classes != 2 or present.all() else None,
        macro_f1=float(
            f1_score(y, prediction, labels=np.arange(classes), average="macro", zero_division=0)
        ),
        log_loss=float(log_loss(y, p, labels=np.arange(classes))),
        support=cm.sum(1).tolist(),
        confusion=cm.tolist(),
    )
    result["auc"] = float(roc_auc_score(y, p[:, 1])) if classes == 2 and present.all() else None
    if classes == 2:
        result.update(
            recall_low=float(recalls[0]) if present[0] else None,
            recall_high=float(recalls[1]) if present[1] else None,
        )
    return result


def participant_metrics(y, p, subjects):
    return {str(s): metrics(y[subjects == s], p[subjects == s]) for s in np.unique(subjects)}


def validation_score(y, p, subjects):
    scores = participant_metrics(y, p, subjects)
    if any(r["uar"] is None for r in scores.values()):
        return -float(np.mean([r["log_loss"] for r in scores.values()]))
    return float(np.mean([r["uar"] for r in scores.values()]))


def infer(model, x, indices, batch_size=1024, features=False):
    model.eval()
    result = []
    with torch.inference_mode():
        for start in range(0, len(indices), batch_size):
            feature, logits = model(x[indices[start : start + batch_size]])
            result.append((feature if features else logits.softmax(1)).cpu().numpy())
    return np.concatenate(result)


def train_model(x, source_y, roles, subjects, job, directory, cfg=None):
    """Target labels are deliberately absent from this API and from source_y."""
    cfg = cfg or settings("unimodal/adaptation")
    device = x.device
    seed = job["seed"]
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(1)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    model = Model(
        job["stream"], job["family"], x.shape[1:], job["classes"], cfg["latent_dim"]
    ).to(device)
    initial_hash = hashlib.sha256(
        b"".join(p.detach().cpu().numpy().tobytes() for p in model.parameters())
    ).hexdigest()
    train, valid, target = [np.flatnonzero(roles == r) for r in ["train", "val", "test"]]
    if not np.all(source_y[target] == -999):
        raise ValueError("Target labels are visible")
    y = torch.tensor(np.where(source_y < 0, 0, source_y), dtype=torch.long, device=device)
    # Give each participant equal mass before balancing source training classes.
    sizes = dict(zip(*np.unique(subjects[train], return_counts=True)))
    sw = np.asarray([1 / sizes[s] for s in subjects[train]])
    sw /= sw.mean()
    class_count = np.bincount(source_y[train], weights=sw, minlength=job["classes"])
    if np.any(class_count == 0):
        raise ValueError("Source training data must cover all classes")
    class_weight = len(train) / (job["classes"] * class_count)
    weight = np.zeros(len(x), dtype=np.float32)
    weight[train] = sw * class_weight[source_y[train]]
    weight = torch.tensor(weight, device=device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"]
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.3, patience=20, min_lr=1e-5
    )
    source_rng = np.random.default_rng(seed)
    target_rng = np.random.default_rng(seed + 10000)
    best_key, best_state, best_epoch = None, None, None
    history = []
    max_epochs = cfg["max_epochs"]
    extended = False
    started = time.time()
    log_path = directory / "epochs.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log:
        for epoch in range(1, cfg["extended_max_epochs"] + 1):
            model.train()
            order = source_rng.permutation(train)
            ce_sum, da_sum, batches = 0.0, 0.0, 0
            for offset in range(0, len(order), cfg["batch_size"]):
                ix = order[offset : offset + cfg["batch_size"]]
                if len(ix) < 2:
                    continue
                feature, logits = model(x[ix])
                ce = (F.cross_entropy(logits, y[ix], reduction="none") * weight[ix]).mean()
                da = logits.sum() * 0
                if job["adaptation"] != "Source-only":
                    align_n = min(len(ix), cfg["alignment_batch_size"])
                    target_ix = target_rng.choice(
                        target, size=align_n, replace=len(target) < align_n
                    )
                    target_feature, target_logits = model(x[target_ix])
                    da = adaptation_loss(
                        job["adaptation"],
                        model,
                        feature[:align_n],
                        logits[:align_n],
                        y[ix[:align_n]],
                        target_feature,
                        target_logits,
                        min(epoch / cfg["max_epochs"], 1),
                        epoch,
                        cfg["max_epochs"],
                        cfg["pseudo_label_confidence"],
                    )
                loss = ce + cfg["alignment_weight"] * da
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite loss")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
                optimizer.step()
                ce_sum += float(ce.detach())
                da_sum += float(da.detach())
                batches += 1
            average_ce = ce_sum / batches
            scheduler.step(average_ce)
            record = dict(
                epoch=epoch,
                source_classification_loss=average_ce,
                domain_loss=da_sum / batches,
                learning_rate=optimizer.param_groups[0]["lr"],
                elapsed_seconds=time.time() - started,
            )
            if epoch == 1 or epoch % cfg["eval_interval"] == 0:
                probability = infer(model, x, valid)
                score = validation_score(source_y[valid], probability, subjects[valid])
                val_loss = np.mean(
                    [
                        r["log_loss"]
                        for r in participant_metrics(
                            source_y[valid], probability, subjects[valid]
                        ).values()
                    ]
                )
                key = (score, -val_loss)
                record.update(validation_score=score, validation_loss=float(val_loss))
                if best_key is None or key > best_key:
                    best_key, best_epoch = key, epoch
                    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            history.append(record)
            log.write(json.dumps(record) + "\n")
            log.flush()

            plateau = False
            if len(history) >= 40:
                previous = np.mean([r["source_classification_loss"] for r in history[-40:-20]])
                recent = np.mean([r["source_classification_loss"] for r in history[-20:]])
                plateau = (previous - recent) / max(abs(previous), 1e-8) < cfg[
                    "plateau_relative_tolerance"
                ]
            if (
                epoch >= cfg["min_epochs"]
                and plateau
                and epoch - best_epoch >= cfg["patience_epochs"]
            ):
                break
            if epoch >= max_epochs:
                if not plateau and not extended:
                    extended = True
                    max_epochs = cfg["extended_max_epochs"]
                else:
                    break
    model.load_state_dict(best_state)
    fit = dict(
        initial_parameter_sha256=initial_hash,
        epochs=epoch,
        selected_epoch=best_epoch,
        validation_score=best_key[0],
        source_loss_initial=history[0]["source_classification_loss"],
        source_loss_final=history[-1]["source_classification_loss"],
        fit_status="source_loss_plateau" if plateau else "extended_budget_exhausted",
        extended_budget=extended,
        weights_saved=False,
        seconds=time.time() - started,
    )
    # Keep fitting the task classifier to source labels after feature adaptation for all LR variants.
    if job["family"] == "ML":
        train_z, valid_z, test_z = [
            infer(model, x, ix, features=True) for ix in [train, valid, target]
        ]
        scaler = StandardScaler().fit(train_z)
        candidates = []
        for c in cfg["lr_grid"]:
            head = LogisticRegression(
                C=c, max_iter=20000, class_weight="balanced", random_state=seed
            )
            with warnings.catch_warnings():
                warnings.simplefilter("error", ConvergenceWarning)
                head.fit(scaler.transform(train_z), source_y[train], sample_weight=sw)
            vp = head.predict_proba(scaler.transform(valid_z))
            candidates.append(
                (validation_score(source_y[valid], vp, subjects[valid]), -c, head)
            )
        _, neg_c, head = max(candidates, key=lambda t: t[:2])
        fit["lr_C"] = -neg_c
        probability = head.predict_proba(scaler.transform(test_z))
    else:
        probability = infer(model, x, target)
    return probability, fit
