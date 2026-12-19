"""Offline calibration for mutually exclusive multiclass raw logits."""

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.special import logsumexp, softmax


def _arrays(logits, labels):
    x, y = np.asarray(logits), np.asarray(labels)
    if x.ndim != 2 or not len(x) or x.shape[1] < 2 or x.dtype.kind not in "fiu":
        raise ValueError("Expected a nonempty numeric N by C matrix with C >= 2")
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite logits")
    if y.shape != (len(x),) or y.dtype.kind not in "iu" or np.any((y < 0) | (y >= x.shape[1])):
        raise ValueError("Expected one integer class index per row")
    return x.astype(float), y


def _temperature(value):
    if isinstance(value, bool) or not isinstance(value, (float, int)) or not np.isfinite(value) or value <= 0:
        raise ValueError("Expected a finite positive temperature")
    return value


def _fit_temperature(x, y):
    centered = x - x.max(axis=1, keepdims=True)
    truth = centered[np.arange(len(y)), y]

    def slope(beta):
        return np.mean((softmax(centered * beta, axis=1) * centered).sum(axis=1) - truth)

    if np.all(centered == 0):
        return 1.0
    if slope(0) >= 0 or np.all(truth == 0):
        raise ValueError("Fit NLL has no unique finite positive optimum")
    upper = 1.0
    while slope(upper) < 0:
        upper *= 2
        if not np.isfinite(upper):
            raise ValueError("Unresolved temperature")
    return float(1 / brentq(slope, 0, upper, xtol=np.finfo(float).tiny))


def _metrics(x, y, temperature=1.0):
    scaled = (x - x.max(axis=1, keepdims=True)) / _temperature(temperature)
    p = softmax(scaled, axis=1)
    confidence = p.max(axis=1)
    correct = x.argmax(axis=1) == y
    bins = np.searchsorted(np.linspace(0, 1, 16)[1:], confidence)
    residual = np.bincount(bins, weights=correct - confidence, minlength=15)
    indices = np.arange(len(y)), y
    nll = np.mean(logsumexp(scaled, axis=1) - scaled[indices])
    p[indices] -= 1
    return dict(ece=float(abs(residual).sum() / len(y)), accuracy=float(correct.mean()),
                correct=int(correct.sum()), mean_confidence=float(confidence.mean()),
                brier=float(np.mean((p * p).sum(axis=1))), nll=float(nll))


def _strings(values):
    return isinstance(values, list) and all(isinstance(v, str) and v.strip() for v in values)


def _validate(batch, split):
    if (batch.get("task"), batch.get("score_type"), batch.get("split")) != (
        "exclusive_multiclass", "raw_logits", split
    ):
        raise ValueError(f"Expected exclusive_multiclass raw_logits for {split}")
    x, y = _arrays(batch["logits"], batch["labels"])
    classes = batch["classes"]
    if not _strings(classes) or len(classes) != x.shape[1] or len(set(classes)) != len(classes):
        raise ValueError("Expected ordered unique class names for each column")
    groups = batch["recording_groups"]
    if not _strings(groups) or len(groups) != len(y):
        raise ValueError("Expected one recording group per row")
    keys = ("model", "model_version", "source")
    if not _strings([batch.get(k) for k in keys]):
        raise ValueError("Missing model identity, version or source")
    return x, y


def _provenance(batch):
    digest = hashlib.sha256(json.dumps(batch, sort_keys=True, allow_nan=False,
                                       separators=(",", ":")).encode()).hexdigest()
    return dict(source=batch["source"], batch_sha256=digest, rows=len(batch["labels"]),
                recording_groups=sorted(set(batch["recording_groups"])))


def fit(batch):
    x, y = _validate(batch, "fit")
    return dict(model=batch["model"], model_version=batch["model_version"], classes=list(batch["classes"]),
                temperature=_fit_temperature(x, y), fit=_provenance(batch),
                fit_utc=datetime.now(timezone.utc).isoformat())


def evaluate(batch, artifact):
    x, y = _validate(batch, "eval")
    if any(batch[k] != artifact[k] for k in ("model", "model_version", "classes")):
        raise ValueError("Model, version or ordered classes differ from fit")
    if set(batch["recording_groups"]).intersection(artifact["fit"]["recording_groups"]):
        raise ValueError("Recording group shared by fit and eval")
    return dict(calibration=artifact, evaluation=_provenance(batch),
                eval_utc=datetime.now(timezone.utc).isoformat(), before=_metrics(x, y),
                after=_metrics(x, y, artifact["temperature"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="operation", required=True)
    for name in ("fit", "eval"):
        command = sub.add_parser(name)
        command.add_argument("batch", type=Path)
        if name == "eval":
            command.add_argument("artifact", type=Path)
        command.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        batch = json.loads(args.batch.read_text())
        result = fit(batch) if args.operation == "fit" else evaluate(batch, json.loads(args.artifact.read_text()))
        payload = json.dumps(result, indent=2, allow_nan=False) + "\n"
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(payload)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        parser.exit(2, f"{exc}\n")


if __name__ == "__main__":
    main()
