"""Trial-balanced pooling with equal subject mass."""

import hashlib

import numpy as np
import torch

from ..data import SUBJECTS, validate_subjects
from .learning import AFFECT, COUNTS


class Dataset:
    def __init__(self, data, role, video, physio, fold, device):
        self.data = data
        self.device = device
        self.role = role
        self.fold = fold
        person, trial = data["person"], data["trial"]
        unique_trial, first = np.unique(trial, return_index=True)
        if not np.array_equal(unique_trial, np.arange(len(data["stimulus"]))):
            raise ValueError("Trial indices must match the stimulus table")
        if not np.array_equal(person, person[first][trial]):
            raise ValueError("A trial cannot span participants")
        if not np.array_equal(data["y"], data["y"][first][trial]):
            raise ValueError("Emotion labels must be constant within a trial")
        self.first = first
        for task, classes in enumerate(COUNTS[:4]):
            if set(data["y"][:, task]) != set(range(classes)):
                raise ValueError(f"Unexpected class support for emotion task {task}")
        if not np.array_equal(np.unique(person), np.arange(len(SUBJECTS))):
            raise ValueError("Incomplete participant roster")
        validate_subjects(person, role)

        # Each participant contributes equally, with equal weight for each of their trials.
        windows_per_trial = np.bincount(trial)
        trials_per_person = np.bincount(person[first])
        self.trial_weight = 1 / (windows_per_trial[trial] * trials_per_person[person])

        x = np.column_stack([video, physio])
        train = role == "train"
        mean, std = x[train].mean(0), x[train].std(0)
        x = (x - mean) / np.where(std > 1e-6, std, 1)
        self.preprocess_hash = hashlib.sha256(mean.tobytes() + std.tobytes()).hexdigest()
        self.train_people = np.unique(person[train])
        self.mmse_center = float(data["mmse"][self.train_people].mean())
        self.mmse_scale = float(data["mmse"][self.train_people].std())
        self.parts = {}
        for split in ("train", "val", "test"):
            rows = np.flatnonzero(role == split)
            people, inverse = np.unique(person[rows], return_inverse=True)
            pooling = np.zeros((len(people), len(rows)), dtype=np.float32)
            pooling[inverse, np.arange(len(rows))] = self.trial_weight[rows]
            if not np.allclose(pooling.sum(1), 1.0):
                raise ValueError(f"Invalid participant pooling weights in {split}")
            self.parts[split] = dict(
                rows=rows,
                people=people,
                x=self.tensor(x[rows]),
                pooling=self.tensor(pooling),
                weight=self.tensor(self.trial_weight[rows].astype(np.float32)),
            )

    def tensor(self, x):
        return torch.as_tensor(x, device=self.device)

    def targets(self, group=None, permutation=None):
        data, first = self.data, self.first
        donor_people = np.arange(len(SUBJECTS))
        donor_trials = np.arange(len(first))
        if group is not None:
            rng = np.random.default_rng([602, self.fold, permutation, int(group == "cog")])
            if group == "cog":
                donor_people[self.train_people] = rng.permutation(self.train_people)
            else:
                for stimulus in np.unique(data["stimulus"]):
                    ix = np.flatnonzero(
                        (data["stimulus"] == stimulus) & (self.role[first] == "train")
                    )
                    if len(ix) < 2:
                        raise ValueError("Shuffling needs two training trials per stimulus")
                    donor_trials[ix] = rng.permutation(ix)
                if not np.array_equal(data["stimulus"][donor_trials], data["stimulus"]):
                    raise ValueError("Shuffling changed stimulus assignment")
                if not np.array_equal(self.role[first][donor_trials], self.role[first]):
                    raise ValueError("Shuffling crossed split boundaries")
        source_labels = data["y"][first]
        affect = source_labels[donor_trials][data["trial"]]
        mmse = data["mmse"][donor_people]
        labels = {}
        for split, part in self.parts.items():
            rows, people = part["rows"], part["people"]
            labels[split] = [
                self.tensor(affect[rows, task].astype(np.int64)) for task in AFFECT
            ]
            labels[split].extend(
                [
                    self.tensor((mmse[people] <= 26).astype(np.int64)),
                    self.tensor((mmse[people] - self.mmse_center) / self.mmse_scale),
                ]
            )
        ix = self.role[first] == "train"
        counts = (source_labels[ix] != source_labels[donor_trials[ix]]).sum(axis=0).tolist()
        p = self.train_people
        meta = dict(
            trial_donors=donor_trials.tolist(),
            person_donors=donor_people.tolist(),
            changed_affect_trials=counts,
            train_trials=int(ix.sum()),
            changed_mmse=int((data["mmse"][p] != mmse[p]).sum()),
            changed_group=int(((data["mmse"][p] <= 26) != (mmse[p] <= 26)).sum()),
        )
        return labels, meta
