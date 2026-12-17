"""Train joint models and evaluate held-out windows and participants."""

import numpy as np
import torch

from ..data import SUBJECTS, align, participants
from ..metrics import cognitive, emotion
from .dataset import Dataset
from .learning import SPEC, Trainer, settings


def dataset(data, fold, device):
    visual = data.arrays("joint", "benchmarks/joint/video")
    signals = data.arrays("joint", "benchmarks/joint/" + fold)
    trials = data.arrays("joint", "benchmarks/joint/stimulus")
    ids = visual["sample_id"]
    order = align(ids, signals["sample_id"])
    index = {key: i for i, key in enumerate(trials["trial_id"])}
    trial = np.array([index[k.rsplit("/", 1)[0]] for k in ids])
    person = np.array([SUBJECTS.index(k) for k in participants(ids)])
    cohort = dict(
        person=person,
        trial=trial,
        stimulus=trials["stimulus"],
        mmse=data.mmse,
        y=np.array([data.labels[k] for k in ids]),
    )
    return ids, Dataset(
        cohort,
        data.split(ids, fold),
        visual["x"],
        signals["physio"][order],
        int(fold[-1]),
        device,
    )


def run(data, fold, method, seed, device, out, smoke=False):
    tasks, mode = {name: (t, m) for name, t, m in settings()}[method]
    ids, ds = dataset(data, fold, device)
    trainer = Trainer(ds, tasks, mode, seed)
    model = trainer.model
    epochs = 1 if smoke else SPEC["max_epoch"]
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        trainer.optimizer, T_max=epochs, eta_min=SPEC["lr"] * 0.1
    )
    best = float("inf")
    for epoch in range(1, epochs + 1):
        trainer.step(epoch)
        scheduler.step()
        value = trainer.val()
        if value < best:
            selected, best = epoch, value
            state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(state)
    model.eval()
    part = ds.parts["test"]
    with torch.no_grad():
        outputs = model(part)
        pred = {
            f"p{k}": (
                (v[:, 0] * trainer.scale + trainer.center).clamp(0, 30)
                if k == 5
                else v.softmax(1)
            )
            .cpu()
            .numpy()
            for k, v in outputs.items()
        }
    result = dict(
        selected_epoch=selected,
        validation_loss=best,
        parameters=sum(p.numel() for p in model.parameters()),
        preprocessing_sha256=ds.preprocess_hash,
    )
    return save_predictions(ds, ids, pred, out, result)


def save_predictions(ds, ids, pred, out, result):
    part = ds.parts["test"]
    rows, people = part["rows"], part["people"]
    if not all(np.isfinite(x).all() for x in pred.values()):
        raise FloatingPointError("Nonfinite predictions")
    np.savez(
        out / "predictions.npz",
        sample_id=ids[rows],
        subject_id=np.array(SUBJECTS)[people],
        **pred,
    )
    for k in range(4):
        if f"p{k}" in pred:
            result[f"task_{k}"] = emotion(
                participants(ids[rows]), ds.data["y"][rows, k], pred[f"p{k}"].argmax(1), k
            )
    return result


def pooled(data, units, root):
    """Pool held-out cognitive status predictions across folds for one seed."""
    scores = {}
    for unit in units:
        with np.load(root / unit / "predictions.npz", allow_pickle=False) as archive:
            if "p4" not in archive and "p5" not in archive:
                return {}
            for i, subject in enumerate(archive["subject_id"]):
                if subject in scores:
                    raise ValueError("Subject repeated across test folds")
                scores[subject] = (
                    archive["p4"][i, 1] if "p4" in archive else None,
                    archive["p5"][i] if "p5" in archive else None,
                )
    y = data.mmse[[SUBJECTS.index(k) for k in scores]]
    group, mmse = zip(*scores.values())
    return cognitive(
        y,
        None if group[0] is None else np.asarray(group),
        None if mmse[0] is None else np.asarray(mmse),
    )
