"""Matched inputs for cognitive status classification and MMSE score regression."""

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import StandardScaler

from ..data import SUBJECTS, align
from ..metrics import cognitive

SOURCES = {"V": ("timesformer",), "E": ("signal_jepa",), "C": ("ecgfounder", "ecg_fm")}
DEMOGRAPHICS = {"age": 0, "education": 1, "sex": 2}


def scale(x, train):
    return np.clip(StandardScaler().fit(x[train]).transform(x), -5, 5)


def recording(x, train):
    """Fit PCA per encoder, then equalize total variance across encoders."""
    x = scale(x, train)
    pca = PCA(n_components=3, svd_solver="full").fit(x[train])
    z = pca.transform(x)[:, pca.explained_variance_ > 1e-10]
    if not z.shape[1]:
        return np.zeros((len(x), 1))
    return scale(z, train) / np.sqrt(z.shape[1])


def design(data, fold, train, streams, demo):
    blocks = []
    if streams:
        bank = data.arrays("cognition", "benchmarks/cognition/" + fold)
        order = align(SUBJECTS, bank["subject_id"])
        for stream in streams:
            for key in SOURCES[stream]:
                blocks.append(recording(bank[key + "_temporal"][order], train))
    if demo:
        matrix = data.arrays("demographics", "benchmarks/cognition/demographics")
        order = align(SUBJECTS, matrix["subject_id"])
        columns = [DEMOGRAPHICS[k] for k in demo]
        z = scale(matrix["x"][order][:, columns].astype(float), train) / np.sqrt(len(columns))
        blocks.append(0.5 / np.sqrt(2) * z if blocks else z)
    if not blocks:
        raise ValueError("Select recordings or demographics")
    return np.column_stack(blocks)


def run(data, fold, streams, demo, regime, out):
    roles = data.subject_roles(fold)
    tr, va, te = [roles == r for r in ("train", "val", "test")]
    x = design(data, fold, tr, streams, demo)
    y = data.mmse.astype(float)
    group = (y <= 26).astype(int)
    search = regime == "compact"
    classifiers = {}
    regressors = {}
    for c in (0.3, 0.03, 3.0) if search else (0.3,):
        model = LogisticRegression(
            C=c, random_state=7, max_iter=10000, class_weight="balanced", solver="liblinear"
        )
        pred = model.fit(x[tr], group[tr]).predict_proba(x)[:, 1]
        classifiers[round(balanced_accuracy_score(group[va], pred[va] >= 0.5), 12), -c] = pred
    for alpha in (10.0, 100.0, 1.0) if search else (10.0,):
        estimate = Ridge(alpha=alpha, solver="svd").fit(x[tr], y[tr]).predict(x).clip(0, 30)
        regressors[round(-np.abs(estimate[va] - y[va]).mean(), 12), alpha] = estimate
    best_c = max(classifiers)
    best_alpha = max(regressors)
    probability = classifiers[best_c][te]
    prediction = regressors[best_alpha][te]
    np.savez(
        out / "predictions.npz",
        subject_id=np.array(SUBJECTS)[te],
        probability=probability,
        prediction=prediction,
    )
    return dict(
        metrics=cognitive(y[te], probability, prediction), C=-best_c[1], alpha=best_alpha[1]
    )
