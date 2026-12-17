"""Run every clip of the species the model knows through the model.

A model label is matched to one of our species when the names are the same, ignoring case.
"""
import hashlib
import json
import os
import platform
import subprocess
import time
from datetime import date

import librosa
import numpy as np
import pandas as pd
import tensorflow as tf

MODEL_DIR = "repo/src/production/engine/models/efficientnetv2"
MODEL_FILE = os.path.join(MODEL_DIR, "efficientnetv2_project_echo.tflite")

interpreter = tf.lite.Interpreter(model_path=MODEL_FILE)
interpreter.allocate_tensors()
model_input = interpreter.get_input_details()[0]
model_output = interpreter.get_output_details()[0]
labels = json.load(open(os.path.join(MODEL_DIR, "class_mapping.json")))["classes"]
config = json.load(open(os.path.join(MODEL_DIR, "preprocess_config.json")))
sample_rate = int(config["target_sr"])

metadata = pd.read_csv("data/dataset/metadata.csv", dtype=str)
metadata = metadata[metadata["status"] == "ok"]

# Match model labels to our species by name
our_species = {}
for species in metadata["species"].unique():
    our_species[species.lower()] = species

label_to_species = {}
for label in labels:
    if label.lower() in our_species:
        label_to_species[label] = our_species[label.lower()]

os.makedirs("results", exist_ok=True)
pd.DataFrame(list(label_to_species.items()), columns=["model_label", "our_species"]) \
    .to_csv("results/model_species.csv", index=False)

clips = metadata[metadata["species"].isin(label_to_species.values())]
print(f"Model labels matched to our species: {len(label_to_species)}")
print(f"Clips: {len(clips)}")

rows = []
started = time.time()
for number, (_, clip) in enumerate(clips.iterrows(), start=1):
    # Same steps as the engine: mel spectrogram, standardised, shape [1, 1, 128, 313]
    audio, _ = librosa.load(clip["clip_path"], sr=sample_rate, mono=True)
    mel = librosa.feature.melspectrogram(y=audio, sr=sample_rate, n_mels=int(config["n_mels"]),
                                         hop_length=int(config["hop_length"]),
                                         fmin=float(config["fmin"]), fmax=float(config["fmax"]))
    mel = librosa.power_to_db(mel, ref=np.max)
    mel = (mel - np.mean(mel)) / (np.std(mel) + 1e-6)

    interpreter.set_tensor(model_input["index"], mel[np.newaxis, np.newaxis, :, :].astype(np.float32))
    interpreter.invoke()
    logits = interpreter.get_tensor(model_output["index"])[0].astype(np.float64)
    probabilities = np.exp(logits - logits.max())
    probabilities = probabilities / probabilities.sum()

    top5 = np.argsort(probabilities)[::-1][:5]
    top5_species = [label_to_species.get(labels[i], labels[i]) for i in top5]
    rows.append({"clip_path": clip["clip_path"], "species": clip["species"],
                 "split": clip["split"], "obs_id": clip["obs_id"],
                 "top1_label": labels[top5[0]],
                 "top1_probability": round(float(probabilities[top5[0]]), 4),
                 "top5_labels": "; ".join(labels[i] for i in top5),
                 "correct_top1": top5_species[0] == clip["species"],
                 "correct_top5": clip["species"] in top5_species})

    if number % 500 == 0 or number == len(clips):
        print(f"Clips {number} of {len(clips)}, {(time.time() - started) / 60:.1f} minutes")

pd.DataFrame(rows).to_csv("results/predictions.csv", index=False)

# Record exactly what was tested
with open(MODEL_FILE, "rb") as f:
    model_sha256 = hashlib.sha256(f.read()).hexdigest()
commit = subprocess.run(["git", "-C", "repo", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
run_info = [{"item": "Date run", "value": date.today().isoformat()},
            {"item": "Model file", "value": MODEL_FILE},
            {"item": "Model SHA-256", "value": model_sha256},
            {"item": "Repo commit", "value": commit},
            {"item": "Python", "value": platform.python_version()},
            {"item": "TensorFlow", "value": tf.__version__},
            {"item": "librosa", "value": librosa.__version__}]
pd.DataFrame(run_info).to_csv("results/run_info.csv", index=False)

print("Saved results/model_species.csv, results/predictions.csv and results/run_info.csv")
