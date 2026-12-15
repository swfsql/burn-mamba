"""Helpers for the LR schedules of the training configs (burn-stack `Lr`).

Uses current burn-stack schema:
- `Chain` (was `Sequence`)
- `Linear.training_steps` (was `steps`)
- `CosineAnnealing.{warmup_training_steps, total_training_steps}`
- `progress.json` field `training_step` (was `step`)
"""
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def rate(lr, step):
    """The rate of the schedule `lr` at the global `step`."""
    ((kind, p),) = lr.items()
    if kind == "Constant":
        return p["lr"]
    if kind == "Linear":
        if step >= p["training_steps"]:
            return p["end"]
        return p["start"] + (p["end"] - p["start"]) * step / p["training_steps"]
    if kind == "CosineAnnealing":
        w = p["warmup_training_steps"]
        t = p["total_training_steps"]
        if step < w:
            return p["max_lr"] * step / w
        if step >= t:
            return p["min_lr"]
        progress = (step - w) / (t - w)
        return p["min_lr"] + 0.5 * (p["max_lr"] - p["min_lr"]) * (1 + math.cos(math.pi * progress))
    if kind == "Chain":
        segment = [s for s in p if s["from"] <= step][-1]
        return rate(segment["lr"], step - segment["from"])
    sys.exit(f"unknown LR kind {kind}")


def segments(training):
    lr = training["training"]["lr"]
    if "Chain" not in lr:
        sys.exit(f"not an LR Chain: {lr}")
    return lr["Chain"]


def cut(training, step, lr):
    kept = [s for s in segments(training) if s["from"] < step]
    training["training"]["lr"] = {"Chain": kept + [{"from": step, "lr": lr}]}


def stage(seq, span, lr):
    if "-" not in span:
        s = int(span)
        return s, {"from": s, "lr": {"Constant": {"lr": lr}}}
    a, b = map(int, span.split("-"))
    if b <= a:
        sys.exit(f"an anneal must end after its start: {span}")
    top = rate({"Chain": seq}, a)
    cosine = {
        "max_lr": top,
        "min_lr": lr,
        "warmup_training_steps": 0,
        "total_training_steps": b - a,
    }
    return a, {"from": a, "lr": {"CosineAnnealing": cosine}}


def run_path(run, name):
    return os.path.join(HERE, "runs", run, name)


def load(path):
    with open(path) as f:
        return json.load(f)


def save(path, obj):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def saved_step(run):
    return load(run_path(run, "progress.json"))["training_step"]
