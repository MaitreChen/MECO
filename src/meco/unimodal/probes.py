"""Linear classifiers over frozen four-second representations."""

import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, recall_score
from sklearn.preprocessing import StandardScaler

from ..data import SUBJECTS, participants
from ..metrics import emotion

VIDEO = ("dinov2_base", "clip_vit_b32", "timesformer", "videomae_large")
SEQUENCES = ("openface_stats_301", "openface_stats_129", "fer_mean")
EEG = ("handcrafted", "labram", "eegpt", "cbramod", "signal_jepa", "eegdino_medium")
ECG = ("handcrafted", "ecg_fm", "ecgfounder", "hubert_ecg_base")
FEATURES = (
    tuple("video/" + v for v in VIDEO + SEQUENCES)
    + tuple("eeg/" + v for v in EEG)
    + tuple("ecg/" + v for v in ECG)
)


def features(data, unit, feature):
    mod, name = feature.split("/")
    p3 = unit.startswith("fold")
    if mod == "video":
        sequence = name in SEQUENCES
        base = "sequences" if sequence else name
        field = name if sequence else "x"
        blocks = []
        for sid in SUBJECTS if p3 else [unit]:
            a = data.arrays("video_" + base, f"features/video/{base}/{sid}")
            valid = (
                a["fer_valid" if name == "fer_mean" else "openface_valid"].astype(bool)
                if sequence
                else np.array([data.masks[k]["video_deep"] == "1" for k in a["sample_id"]])
            )
            blocks.append((a["sample_id"][valid], a[field][valid]))
        return tuple(np.concatenate(parts) for parts in zip(*blocks))
    module = "physio_handcrafted" if name == "handcrafted" else mod + "_" + name
    file = "shared" if p3 and mod == "eeg" and name != "labram" else unit
    protocol = "p3" if p3 else "p1"
    try:
        a = data.arrays(module, f"features/{feature}/{protocol}/{file}")
    except (FileNotFoundError, KeyError) as exc:
        if p3 and name == "hubert_ecg_base":
            raise ValueError(
                "Missing P3 HuBERT-ECG features. Use the V2.0 ecg_hubert_ecg_base.zip."
            ) from exc
        raise
    return a["sample_id"], a["x"]


def validation(y, prob, subjects, binary, classes):
    pred = classes[prob.argmax(1)]
    if not binary:
        return (recall_score(y, pred, labels=np.unique(y), average="macro", zero_division=0),)
    groups = [subjects == s for s in np.unique(subjects)]
    both = all(len(np.unique(y[g])) == 2 for g in groups)
    scores = [
        (
            recall_score(y[g], pred[g], average="macro")
            if both
            else -log_loss(y[g], prob[g], labels=classes)
        )
        for g in groups
    ]
    return np.mean(scores), -log_loss(y, prob, labels=classes)


def run(data, unit, feature, task, out, smoke=False):
    ids, x = features(data, unit, feature)
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite input after quality filtering")
    role = data.split(ids, unit)
    subjects = participants(ids)
    train, val, test = [role == r for r in ("train", "val", "test")]
    y = np.array([data.labels[k][task] for k in ids])
    x = StandardScaler().fit(x[train]).transform(x)
    candidates = {}
    binary = task >= 2
    grid = (0.01, 0.1, 1.0, 10.0, 100.0)
    if smoke or (feature in ("eeg/handcrafted", "ecg/handcrafted") and not binary):
        grid = (1.0,)
    if len(np.unique(y[train])) == 1:
        pred = np.full(test.sum(), y[train][0])
        parameter = None
    else:
        for c in grid:
            model = LogisticRegression(C=c, solver="lbfgs", max_iter=5000, random_state=0)
            with warnings.catch_warnings():
                warnings.simplefilter("error", ConvergenceWarning)
                for limit in (5000, 20000, 50000):
                    try:
                        model.set_params(max_iter=limit).fit(x[train], y[train])
                        break
                    except ConvergenceWarning:
                        if limit == 50000:
                            raise
            score = validation(
                y[val], model.predict_proba(x[val]), subjects[val], binary, model.classes_
            )
            candidates[(*score, -c)] = model
        key = max(candidates)
        parameter = -key[-1]
        pred = candidates[key].predict(x[test])
    np.savez(out / "predictions.npz", sample_id=ids[test], prediction=pred)
    return dict(subjects=emotion(subjects[test], y[test], pred, task), C=parameter)
