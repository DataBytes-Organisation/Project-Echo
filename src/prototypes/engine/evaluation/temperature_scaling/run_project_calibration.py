"""Reproduce the WS3 temperature fit and evaluation on the published T2 splits."""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import io
import json
import random
from collections import defaultdict
from functools import partial
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import librosa
import numpy as np
from ai_edge_litert.interpreter import Interpreter
from scipy.optimize import brentq, minimize_scalar
from scipy.special import logsumexp, softmax

from src.prototypes.engine.benchmarking.calibration_quant_benchmark import (
    brier_score,
    expected_calibration_error,
)

HERE = Path(__file__).resolve().parent
ENGINE_DIR = HERE.parents[3] / "production" / "engine"
HELDOUT_CSV = HERE.parent / "heldout_manifest.csv"
FIT_CSV = HERE / "fit.csv"
EVAL_CSV = HERE / "eval.csv"
MODEL_COMMIT = "bcfa87148ceb34886e3700979298a153a082d6da"
MODEL_SHA = "81169b254b9adfb5ebf0a2651b0b4a2e0fefdc0f857b314bacbfa57ddde2b50f"
SPLIT_SEED = 42
N_BINS = 15


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def fit_paths_by_seed(rows):
    by_label = defaultdict(list)
    for row in rows:
        by_label[int(row["label_id"])].append(row["filepath"])

    rng = random.Random(SPLIT_SEED)
    odd_labels = [label for label, paths in sorted(by_label.items()) if len(paths) % 2]
    rng.shuffle(odd_labels)
    extra_fit = set(odd_labels[: len(odd_labels) // 2])

    fit_paths = set()
    for label, paths in sorted(by_label.items()):
        paths.sort()
        rng.shuffle(paths)
        fit_paths.update(paths[: len(paths) // 2 + (label in extra_fit)])
    return fit_paths


def load_splits():
    fit, evaluation = read_csv(FIT_CSV), read_csv(EVAL_CSV)
    if len(fit) != 355 or len(evaluation) != 355:
        raise ValueError("Expected 355 fit clips and 355 evaluation clips")

    rows = fit + evaluation
    for key in ("filepath", "zip_entry", "sha256"):
        if len({row[key] for row in rows}) != len(rows):
            raise ValueError(f"Duplicate {key} in the fit/eval lists")

    heldout = {row["filepath"]: (row["species"], row["label_id"]) for row in read_csv(HELDOUT_CSV)}
    for row in rows:
        if int(row["split_seed"]) != SPLIT_SEED:
            raise ValueError(f"Wrong split seed for {row['filepath']}")
        if heldout.get(row["filepath"]) != (row["species"], row["label_id"]):
            raise ValueError(f"Clip or label does not match the T2 manifest: {row['filepath']}")

    if {row["filepath"] for row in fit} != fit_paths_by_seed(rows):
        raise ValueError(f"The fit/eval lists do not reproduce the seed-{SPLIT_SEED} split")
    return fit, evaluation


def load_model(engine_dir):
    model_dir = engine_dir / "models" / "efficientnetv2"
    model_path = model_dir / "efficientnetv2_project_echo.tflite"
    if checksum(model_path) != MODEL_SHA:
        raise ValueError("The EfficientNetV2 model does not match the recorded SHA-256")

    classes = json.loads((model_dir / "class_mapping.json").read_text(encoding="utf-8"))["classes"]
    interpreter = Interpreter(model_path=str(model_path), num_threads=3)
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()[0]
    output_details = interpreter.get_output_details()[0]
    if tuple(input_details["shape"]) != (1, 1, 128, 313):
        raise ValueError("Unexpected EfficientNetV2 input shape")
    if len(classes) != 123 or tuple(output_details["shape"]) != (1, 123):
        raise ValueError("Unexpected EfficientNetV2 class mapping or output shape")

    # Load the production method in isolation. Importing EchoEngine also
    # initializes its unrelated legacy models and service dependencies.
    source = engine_dir / "echo_engine.py"
    tree = ast.parse(source.read_text(encoding="utf-8"), filename=str(source))
    engine = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "EchoEngine")
    method_name = "efficientnetv2_preprocess_audio_bytes"
    method = next(node for node in engine.body if isinstance(node, ast.FunctionDef) and node.name == method_name)
    namespace = {"np": np, "io": io, "librosa": librosa}
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(source), "exec"), namespace)
    config = json.loads((model_dir / "preprocess_config.json").read_text(encoding="utf-8"))
    context = SimpleNamespace(
        eff_interpreter=interpreter,
        eff_input_details=[input_details],
        eff_preprocess_config=config,
    )
    preprocess = partial(namespace[method_name], context)
    return interpreter, preprocess, classes, input_details["index"], output_details["index"]


def score_clips(archive, rows, model, split):
    interpreter, preprocess, classes, input_index, output_index = model
    logits, labels = [], []
    for index, row in enumerate(rows, start=1):
        label = int(row["label_id"])
        if not 0 <= label < len(classes) or classes[label] != row["species"]:
            raise ValueError(f"Model label does not match {row['filepath']}")

        raw = archive.read(row["zip_entry"])
        if hashlib.sha256(raw).hexdigest() != row["sha256"]:
            raise ValueError(f"Audio SHA-256 does not match {row['filepath']}")

        tensor, _, _ = preprocess(raw)
        interpreter.set_tensor(input_index, tensor)
        interpreter.invoke()
        scores = interpreter.get_tensor(output_index)[0].astype(np.float64)
        if not np.isfinite(scores).all():
            raise ValueError(f"Non-finite model output for {row['filepath']}")
        logits.append(scores)
        labels.append(label)
        if index % 100 == 0 or index == len(rows):
            print(f"Scored {split} clips: {index}/{len(rows)}", flush=True)
    return np.stack(logits), np.asarray(labels, dtype=int)


def fit_temperature(logits, labels):
    # Negative log-likelihood is convex in the inverse temperature.
    centered = logits - logits.max(axis=1, keepdims=True)
    truth = centered[np.arange(labels.size), labels]

    def derivative(inverse_t):
        probabilities = softmax(centered * inverse_t, axis=1)
        return float(np.mean((probabilities * centered).sum(axis=1) - truth))

    if derivative(0.0) >= 0:
        raise ValueError("Fit NLL has no finite optimum for positive T")
    upper = 1.0
    while derivative(upper) < 0:
        upper *= 2.0
        if upper > 128.0:
            raise ValueError("Fit NLL did not have a resolved finite optimum")
    temperature = 1.0 / brentq(derivative, 0.0, upper, xtol=1e-12)

    def nll_at_log_temperature(log_t):
        inverse_t = np.exp(-log_t)
        return float(np.mean(logsumexp(centered * inverse_t, axis=1) - truth * inverse_t))

    check = minimize_scalar(
        nll_at_log_temperature, bounds=(-4.0, 4.0), method="bounded", options={"xatol": 1e-11}
    )
    if not check.success or not np.isclose(np.exp(check.x), temperature, rtol=1e-6):
        raise ValueError("The two NLL optimizers disagree on T")
    return temperature


def metrics(logits, labels, temperature):
    scaled = logits / temperature
    probabilities = softmax(scaled, axis=1)
    predictions = probabilities.argmax(axis=1)
    if not np.array_equal(predictions, logits.argmax(axis=1)):
        raise ValueError("Temperature scaling unexpectedly changed Top-1 predictions")
    correct = predictions == labels
    return {
        "ece": float(expected_calibration_error(probabilities, labels, N_BINS)),
        "accuracy": float(correct.mean()),
        "correct": int(correct.sum()),
        "mean_confidence": float(probabilities.max(axis=1).mean()),
        "brier": float(brier_score(probabilities, labels)),
        "nll": float(np.mean(logsumexp(scaled, axis=1) - scaled[np.arange(labels.size), labels])),
    }


def summarize(logits, labels, temperature):
    before = metrics(logits, labels, 1.0)
    after = metrics(logits, labels, temperature)
    return {
        "clips": len(labels),
        "species": len(set(labels.tolist())),
        "before": before,
        "after": after,
        "ece_change": after["ece"] - before["ece"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-zip", required=True, type=Path, help="T2 cleaned_dataset.zip")
    parser.add_argument("--output", required=True, type=Path, help="Path for the new metrics JSON")
    args = parser.parse_args()

    fit, evaluation = load_splits()
    model = load_model(ENGINE_DIR)
    with ZipFile(args.dataset_zip) as archive:
        fit_logits, fit_labels = score_clips(archive, fit, model, "fit")
        temperature = fit_temperature(fit_logits, fit_labels)
        eval_logits, eval_labels = score_clips(archive, evaluation, model, "eval")

    result = {
        "model_commit": MODEL_COMMIT,
        "model_sha256": MODEL_SHA,
        "dataset": {
            "archive_file": args.dataset_zip.name,
            "heldout_manifest_sha256": checksum(HELDOUT_CSV),
            "fit_manifest_sha256": checksum(FIT_CSV),
            "eval_manifest_sha256": checksum(EVAL_CSV),
            "hash_verified_matches": len(fit) + len(evaluation),
            "split_seed": SPLIT_SEED,
            "split_counts": {"fit": len(fit), "eval": len(evaluation)},
        },
        "fit_objective": "multiclass negative log-likelihood",
        "ece_bins": N_BINS,
        "temperature": temperature,
        "runtime": {package: version(package) for package in ("ai-edge-litert", "librosa", "numpy", "scipy")},
        "fit": summarize(fit_logits, fit_labels, temperature),
        "evaluation": summarize(eval_logits, eval_labels, temperature),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    summary = result["evaluation"]
    print(f"T = {temperature:.4f}")
    print(f"Evaluation ECE: {summary['before']['ece']:.3%} -> {summary['after']['ece']:.3%}")
    print(f"Evaluation Top-1: {summary['after']['accuracy']:.2%}")
    print(f"Results written to {args.output}")


if __name__ == "__main__":
    main()
