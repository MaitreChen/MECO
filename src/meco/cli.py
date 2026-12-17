"""Run MECO benchmarks for emotion and cognitive status prediction."""

import argparse
import json
import os
import platform
from pathlib import Path

import numpy as np
import sklearn
import torch
from threadpoolctl import threadpool_limits

from .cognition import benchmark as cognition
from .data import SUBJECTS, TASKS, Data
from .joint import benchmark as joint
from .joint import transfer
from .joint.learning import settings
from .multimodal import benchmark as fusion
from .multimodal.linear import LINEAR
from .multimodal.training import METHODS
from .unimodal import domain, probes

FOLDS = tuple(f"fold{i}" for i in range(1, 6))
STREAMS = ("V", "E", "C", "VE", "VC", "EC", "VEC")


def parser():
    root = argparse.ArgumentParser(prog="meco", description=__doc__)
    commands = root.add_subparsers(dest="command", required=True)
    descriptions = {
        "probe": "Train a linear classifier on frozen features",
        "adapt": "Adapt to unlabeled target participants",
        "score": "Evaluate predictions from a completed adaptation run",
        "fusion": "Combine two or three modalities for emotion prediction",
        "cognition": "Classify cognitive status and predict MMSE scores",
        "joint": "Train emotion and cognitive status tasks together",
        "transfer": "Evaluate directional transfer between tasks",
    }
    for name, description in descriptions.items():
        p = commands.add_parser(name, help=description, description=description)
        p.add_argument(
            "--data", type=Path, required=True, help="MECO-V2 root or extracted directory"
        )
        p.add_argument("--out", type=Path, required=True, help="New results directory")
        if name == "score":
            p.add_argument("--run", type=Path, required=True, help="Completed adapt run")
            continue
        if name in ("probe", "fusion"):
            p.add_argument("--protocol", choices=("p1", "p3"), default="p3")
            p.add_argument("--unit", choices=(*SUBJECTS, *FOLDS, "all"), required=True)
        else:
            p.add_argument("--unit", choices=(*FOLDS, "all"), required=True)
        if name in ("probe", "adapt", "fusion"):
            p.add_argument("--task", choices=TASKS, required=True)
        if name != "cognition":
            p.add_argument("--smoke", action="store_true", help="Short execution test only")
        if name in ("adapt", "fusion", "joint", "transfer"):
            p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
            p.add_argument("--seed", type=int, default=0)
        if name == "probe":
            p.add_argument("--feature", choices=probes.FEATURES, required=True)
        if name == "adapt":
            p.add_argument("--stream", choices=("Video", "EEG", "ECG"), required=True)
            p.add_argument("--family", choices=("ML", "DL", "Pretrained"), required=True)
            p.add_argument(
                "--method", choices=("Source-only", "DANN", "JAN", "UDDA"), required=True
            )
        if name == "fusion":
            p.add_argument("--streams", choices=STREAMS[3:], required=True)
            p.add_argument("--method", choices=(*LINEAR, *METHODS), required=True)
        if name == "cognition":
            p.add_argument("--streams", choices=(*STREAMS, "none"), default="VEC")
            p.add_argument(
                "--demo", choices=tuple(cognition.DEMOGRAPHICS), nargs="+", default=[]
            )
            p.add_argument("--regime", choices=("fixed", "compact"), default="fixed")
        if name == "joint":
            p.add_argument(
                "--method", choices=tuple(name for name, _, _ in settings()), default="full"
            )
        if name == "transfer":
            p.add_argument(
                "--method", choices=tuple(arm.name for arm, _ in transfer.arms()), required=True
            )
    return root


def execute(a, data, unit, out):
    task = TASKS.index(a.task) if hasattr(a, "task") else None
    if a.command == "probe":
        return probes.run(data, unit, a.feature, task, out, a.smoke)
    if a.command == "adapt":
        return domain.run(
            data, unit, task, a.stream, a.family, a.method, a.seed, a.device, out, a.smoke
        )
    if a.command == "score":
        return domain.evaluate(data, unit, a.stream, task, a.run / unit / "predictions.npz")
    if a.command == "fusion":
        return fusion.run(data, unit, task, a.streams, a.method, a.seed, a.device, out, a.smoke)
    if a.command == "cognition":
        return cognition.run(
            data, unit, "" if a.streams == "none" else a.streams, a.demo, a.regime, out
        )
    module = transfer if a.command == "transfer" else joint
    return module.run(data, unit, a.method, a.seed, a.device, out, a.smoke)


def aggregate(results):
    """Pool participant-level emotion metrics and summarize cognitive status metrics across folds."""
    summary = {}
    for group in ("subjects", "coverage", "metrics", "task_0", "task_1", "task_2", "task_3"):
        rows = [r[group] for r in results.values() if group in r]
        if not rows:
            continue
        if group != "metrics":
            subjects = {k: v for row in rows for k, v in row.items()}
            if len(subjects) != sum(map(len, rows)):
                raise ValueError("Overlapping test participants")
            rows = list(subjects.values())
        for field in rows[0]:
            values = [r[field] for r in rows if r[field] is not None]
            if field == "windows" or not values:
                continue
            summary[group + "." + field] = dict(
                mean=float(np.mean(values)),
                sd=float(np.std(values, ddof=1)) if len(values) > 1 else None,
                n=len(values),
            )
    return summary


def save(path, content):
    path.write_text(
        json.dumps(content, indent=2, allow_nan=False, default=lambda x: x.item()) + "\n",
        encoding="utf8",
    )


def main():
    cli = parser()
    a = cli.parse_args()
    if a.command == "score":
        manifest = a.run / "run.json"
        if not manifest.is_file():
            cli.error(f"Missing {manifest}. Run 'meco adapt' before scoring.")
        source = json.loads(manifest.read_text("utf8"))
        if source["command"] != "adapt":
            cli.error("Expected an adapt run")
        a.unit, a.stream, a.task = source["unit"], source["stream"], source["task"]
        a.smoke = source["smoke"]
        a.method, a.family, a.seed = source["method"], source["family"], source["seed"]
    allowed = SUBJECTS if getattr(a, "protocol", "p3") == "p1" else FOLDS
    units = allowed if a.unit == "all" else [a.unit]
    if not set(units) <= set(allowed):
        cli.error("Unit does not match protocol")
    if a.command == "cognition" and (
        len(set(a.demo)) != len(a.demo) or (a.streams == "none" and not a.demo)
    ):
        cli.error("Provide unique demographics or at least one stream")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    if getattr(a, "device", "cpu") == "cuda" and not torch.cuda.is_available():
        cli.error("CUDA unavailable")
    if not a.data.is_dir():
        cli.error(f"Missing data directory {a.data}. See Data access in the README.")
    if a.out.exists():
        cli.error("Choose a new output directory")
    data = Data(a.data)
    a.out.mkdir(parents=True)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    results = {}
    with threadpool_limits(1):
        for unit in units:
            dest = a.out / unit
            dest.mkdir()
            try:
                results[unit] = execute(a, data, unit, dest)
            except FileNotFoundError as exc:
                cli.error(f"Missing file {exc.filename}. Check the V2.0 packages and paths.")
            save(dest / "metrics.json", results[unit])
            print(f"Completed {unit}", flush=True)
    report = {k: v for k, v in vars(a).items() if not isinstance(v, Path)}
    if a.command in ("joint", "transfer"):
        report["pooled_cognition"] = joint.pooled(data, units, a.out)
    report.update(
        python=platform.python_version(),
        torch=torch.__version__,
        numpy=np.__version__,
        sklearn=sklearn.__version__,
        summary=aggregate(results),
    )
    save(a.out / "run.json", report)
    print(json.dumps({**report["summary"], **report.get("pooled_cognition", {})}, indent=2))
