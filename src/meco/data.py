"""Read selected MECO modules directly from ZIPs or from a single extracted tree."""

import csv
import io
import json
from functools import cached_property
from pathlib import Path
from zipfile import ZipFile

import numpy as np

TASKS = ("sentiment", "emotion", "valence", "arousal")
CLASSES = (3, 5, 2, 2)
SUBJECTS = tuple(f"S{i}" for i in range(1, 43))
ROLES = {"train", "val", "test"}


def settings(name):
    return json.loads((Path(__file__).parent / (name + ".json")).read_text("utf8"))


def align(ids, reference):
    """Return indices into reference in the requested order, rejecting incomplete joins."""
    positions = {key: i for i, key in enumerate(reference)}
    if (
        len(positions) != len(reference)
        or len(set(ids)) != len(ids)
        or set(ids) != positions.keys()
    ):
        raise ValueError("ID sets must match one-to-one")
    return np.asarray([positions[k] for k in ids], dtype=int)


def targets(row):
    if not all(1 <= float(row[k]) <= 9 for k in ("valence", "arousal")):
        raise ValueError("Ratings must be within 1–9")
    return (
        ("negative", "neutral", "positive").index(row["sentiment_3"]),
        ("angry", "sadness", "tension", "neutral", "happiness").index(row["emotion_5"]),
        int(float(row["valence"]) > 5),
        int(float(row["arousal"]) > 5),
    )


def participants(ids):
    return np.asarray([k.partition("/")[0] for k in ids])


class Data:
    def __init__(self, root):
        self.root = Path(root)
        self.archived = (self.root / "packages").is_dir()

    def read(self, module, name):
        if self.archived:
            with ZipFile(self.root / "packages" / (module + ".zip")) as z:
                return z.read(name)
        return (self.root / name).read_bytes()

    def arrays(self, module, name):
        with np.load(
            io.BytesIO(self.read(module, name + ".npz")), allow_pickle=False
        ) as archive:
            return dict(archive)

    def table(self, module, name, key="sample_id"):
        rows = list(
            csv.DictReader(io.StringIO(self.read(module, name + ".csv").decode("utf-8-sig")))
        )
        data = {row[key]: row for row in rows}
        if not data or len(data) != len(rows):
            raise ValueError(f"Empty or duplicate keys in {name}")
        return data

    @cached_property
    def roles(self):
        return self.table("core", "splits/roles")

    @cached_property
    def labels(self):
        return {k: targets(row) for k, row in self.table("core", "labels/emotion").items()}

    @cached_property
    def masks(self):
        return self.table("core", "metadata/masks")

    @cached_property
    def mmse(self):
        scores = self.table("cognition", "labels/cognition", "subject_id")
        align(SUBJECTS, scores)
        return np.array([float(scores[s]["mmse"]) for s in SUBJECTS], dtype=np.float32)

    def split(self, ids, unit):
        """Return the released role vector in feature order without inventing a split."""
        field = "p3_" + unit if unit.startswith("fold") else "p1"
        result = np.array([self.roles[k][field] for k in ids])
        if set(result) != ROLES or len(set(ids)) != len(ids):
            raise ValueError(f"Invalid split for {unit}")
        if field == "p1":
            if set(participants(ids)) != {unit}:
                raise ValueError("Mixed P1 subjects")
        else:
            validate_subjects(participants(ids), result)
        return result

    def subject_roles(self, fold):
        ids = list(self.roles)
        mapping = dict(zip(participants(ids), self.split(ids, fold)))
        if set(mapping) != set(SUBJECTS):
            raise ValueError("Incomplete subject roster")
        return np.array([mapping[s] for s in SUBJECTS])


def validate_subjects(subjects, roles):
    if len(subjects) != len(roles):
        raise ValueError("Each participant entry needs a split assignment")
    assigned = {}
    for s, r in zip(subjects, roles):
        if assigned.setdefault(s, r) != r:
            raise ValueError(f"{s} crosses P3 partitions")
