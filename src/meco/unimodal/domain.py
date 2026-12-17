"""Transductive training and independently callable target scoring."""

import numpy as np
import torch

from ..data import CLASSES, ROLES, align, participants, settings, validate_subjects
from ..metrics import emotion
from .adaptation import train_model


def validate(ids, roles, labels):
    if len(set(ids)) != len(ids) or set(roles) != ROLES or labels.shape != (len(ids), 4):
        raise ValueError("Invalid UDA training cohort")
    validate_subjects(participants(ids), roles)
    if not np.all(labels[roles == "test"] == -999):
        raise ValueError("Target labels must be masked")
    source = labels[roles != "test"]
    if np.any(source < 0) or np.any(source >= np.array(CLASSES)):
        raise ValueError("Invalid source labels")


def run(data, fold, task, stream, family, method, seed, device, out, smoke=False):
    prefix = f"benchmarks/uda/{stream.lower()}/{fold}/"
    cohort = data.arrays("uda_inputs", prefix + "training")
    ids, roles, labels = (cohort[k] for k in ("sample_id", "role", "labels"))
    validate(ids, roles, labels)
    features = data.arrays("uda_inputs", prefix + family.lower())
    x = features["x"][align(ids, features["sample_id"])]
    job = dict(
        stream=stream, family=family, adaptation=method, seed=seed, classes=CLASSES[task]
    )
    cfg = settings("unimodal/adaptation")
    if smoke:
        cfg.update(max_epochs=1, extended_max_epochs=1)
    prob, report = train_model(
        torch.as_tensor(x, dtype=torch.float32, device=device),
        labels[:, task],
        roles,
        participants(ids),
        job,
        out,
        cfg,
    )
    test_ids = ids[roles == "test"]
    np.savez(out / "predictions.npz", sample_id=test_ids, probability=prob)
    return report


def evaluate(data, fold, stream, task, predictions):
    with np.load(predictions, allow_pickle=False) as z:
        ids, prob = z["sample_id"], z["probability"]
    if (
        prob.shape != (len(ids), CLASSES[task])
        or not np.isfinite(prob).all()
        or np.any((prob < 0) | (prob > 1))
        or not np.allclose(prob.sum(1), 1, atol=1e-5)
    ):
        raise ValueError("Invalid target probabilities")
    target = data.arrays("uda_evaluation", f"benchmarks/uda/{stream.lower()}/{fold}/evaluation")
    truth = target["labels"][align(ids, target["sample_id"]), task]
    return dict(subjects=emotion(participants(ids), truth, prob.argmax(1), task))
