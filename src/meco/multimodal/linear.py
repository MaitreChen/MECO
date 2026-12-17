"""Early concatenation and validation-weighted late fusion."""

from itertools import product

import numpy as np
from sklearn.linear_model import LogisticRegression

from .training import validation

LINEAR = ("early_linear", "late_equal", "late_weighted", "stacking", "confidence_weighted")


def fit_linear(method, parts, y, roles, subjects, binary):
    tr, va = roles == "train", roles == "val"
    classes = np.unique(y[tr])
    score = validation(y[va], subjects[va], classes, binary)

    def criterion(prob):
        value, nll = score(np.log(np.maximum(prob[va], 1e-30)))
        return value, -nll if binary else 0

    inputs = [np.column_stack(parts)] if method == "early_linear" else parts
    outputs = []
    parameters = []
    for x in inputs:
        candidates = {}
        for c in (0.01, 0.1, 1.0, 10.0, 100.0):
            model = LogisticRegression(C=c, max_iter=5000, solver="lbfgs", random_state=0).fit(
                x[tr], y[tr]
            )
            prob = model.predict_proba(x)
            candidates[(*criterion(prob), -c)] = prob
        best = max(candidates)
        outputs.append(candidates[best])
        parameters.append(-best[-1])
    weights = np.full(len(inputs), 1.0 / len(inputs))
    if method == "late_weighted":
        grid = [np.array(w) / 4 for w in product(range(5), repeat=len(inputs)) if sum(w) == 4]
        weights = max(
            grid, key=lambda w: (*criterion(np.tensordot(w, outputs, axes=1)), -w @ w, tuple(w))
        )
    report = dict(C=parameters)
    if method == "stacking":
        x = np.column_stack(outputs)
        if len(np.unique(y[va])) < 2:
            raise ValueError("Stacking requires two validation classes")
        stack = LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000).fit(x[va], y[va])
        classes = stack.classes_
        prob = stack.predict_proba(x)
    elif method == "confidence_weighted":
        matrix = np.stack(outputs)
        confidence = 1 + (matrix * np.log(matrix.clip(np.finfo(float).tiny))).sum(-1) / np.log(
            len(classes)
        )
        weights = confidence.clip(0, 1) + 1e-8
        weights /= weights.sum(0, keepdims=True)
        prob = (matrix * weights[:, :, None]).sum(0)
    else:
        report["weights"] = weights.tolist()
        prob = np.tensordot(weights, outputs, axes=1)
    if len(outputs) > 1:
        test = roles == "test"
        report["coverage"] = coverage(
            subjects[test],
            y[test],
            np.stack(outputs)[:, test].argmax(2),
            prob[test].argmax(1),
            np.unique(y[tr]),
            classes,
        )
    return prob, classes, report


def coverage(subjects, y, single, fused, source_classes, classes):
    """Track realized corrections and newly introduced errors relative to video."""
    correct = source_classes[single] == y
    video = correct[-1]
    available = correct[:-1].any(axis=0)
    final = classes[fused] == y
    rows = {}
    for subject in np.unique(subjects):
        mask = subjects == subject

        def rate(event):
            return float(event[mask].mean())

        rows[str(subject)] = dict(
            video_accuracy=rate(video),
            fusion_accuracy=rate(final),
            recovered=rate(~video & final),
            corrupted=rate(video & ~final),
            realized=rate(~video & available & final),
            missed=rate(~video & available & ~final),
            novel=rate(~video & ~available & final),
            oracle_accuracy=rate(video | available),
            net=rate(final) - rate(video),
        )
    return rows
