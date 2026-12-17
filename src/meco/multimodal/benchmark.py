"""Frozen encoder selection and fold-safe temporal contexts."""

import numpy as np

from ..data import participants, settings
from ..metrics import emotion
from .linear import LINEAR, fit_linear
from .training import COMBOS, TEMPORAL, fit, temporal_rows


def selected(unit, task, combo):
    group = "binary" if task >= 2 else "categorical"
    choices = settings("multimodal/encoders")[unit][group]
    names = [choices[k] for k in COMBOS[combo]]
    return names, settings("multimodal/training")[group]


def run(data, unit, task, combo, method, seed, device, out, smoke=False):
    if method == "misa_video_private" and "V" not in combo:
        raise ValueError("misa_video_private requires video. Choose VE, VC or VEC.")
    names, config = selected(unit, task, combo)
    protocol = "p3" if unit.startswith("fold") else "p1"
    source = data.arrays("fusion", f"benchmarks/fusion/{protocol}/{unit}")
    if "ecg_hubert_base" in names and "ecg_hubert_base" not in source:
        raise ValueError("Missing HuBERT-ECG projection. Use the updated V2 fusion.zip.")
    ids = source["sample_id"]
    roles = data.split(ids, unit)
    if method in TEMPORAL:
        rows = temporal_rows(ids, roles)
        parts = [source[name][rows] for name in names]
        ids = ids[rows[:, -1]]
        roles = data.split(ids, unit)
    else:
        parts = [source[name] for name in names]
    subjects = participants(ids)
    y = np.array([data.labels[k][task] for k in ids])
    if method in LINEAR:
        prob, classes, report = fit_linear(method, parts, y, roles, subjects, task >= 2)
        if "V" not in combo:
            report.pop("coverage", None)
    else:
        prob, classes, report = fit(
            method, parts, y, roles, subjects, seed, config, out, smoke, device
        )
    test = roles == "test"
    np.savez(
        out / "predictions.npz", sample_id=ids[test], classes=classes, probability=prob[test]
    )
    return dict(
        encoders=names,
        subjects=emotion(subjects[test], y[test], classes[prob[test].argmax(1)], task),
        **report,
    )
