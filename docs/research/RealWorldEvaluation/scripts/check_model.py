"""Check that the model loads and runs, using two example clips that come with the engine."""
import json
import os

import librosa
import numpy as np
import pandas as pd
import tensorflow as tf

MODEL_DIR = "repo/src/production/engine/models/efficientnetv2"
CLIPS = ["repo/src/production/engine/yamnet_dir/cat-goat-dingo.wav",
         "repo/src/production/engine/yamnet_dir/cat-ul-goat.wav"]

interpreter = tf.lite.Interpreter(model_path=os.path.join(MODEL_DIR, "efficientnetv2_project_echo.tflite"))
interpreter.allocate_tensors()
model_input = interpreter.get_input_details()[0]
model_output = interpreter.get_output_details()[0]
labels = json.load(open(os.path.join(MODEL_DIR, "class_mapping.json")))["classes"]
config = json.load(open(os.path.join(MODEL_DIR, "preprocess_config.json")))

sample_rate = int(config["target_sr"])
length = int(sample_rate * float(config["duration_s"]))

print("Model input shape:", list(model_input["shape"]))
print("Model output shape:", list(model_output["shape"]))
print("Model labels:", len(labels))

rows = []
for clip in CLIPS:
    # Same steps as the engine: first 5 seconds, padded with silence if shorter
    audio, _ = librosa.load(clip, sr=sample_rate, mono=True)
    audio = audio[:length]
    audio = np.pad(audio, (0, length - len(audio)))

    mel = librosa.feature.melspectrogram(y=audio, 
                                         sr=sample_rate, 
                                         n_mels=int(config["n_mels"]),
                                         hop_length=int(config["hop_length"]),
                                         fmin=float(config["fmin"]), 
                                         fmax=float(config["fmax"]))
    mel = librosa.power_to_db(mel, ref=np.max)
    mel = (mel - np.mean(mel)) / (np.std(mel) + 1e-6)

    interpreter.set_tensor(model_input["index"], mel[np.newaxis, np.newaxis, :, :].astype(np.float32))
    interpreter.invoke()
    logits = interpreter.get_tensor(model_output["index"])[0].astype(np.float64)
    probabilities = np.exp(logits - logits.max())
    probabilities = probabilities / probabilities.sum()

    print()
    print(os.path.basename(clip))
    top5 = np.argsort(probabilities)[::-1][:5]
    for rank, index in enumerate(top5, start=1):
        print(f"{rank} {labels[index]:30} {probabilities[index] * 100:.2f}%")
        rows.append({"clip": os.path.basename(clip), "rank": rank, "label": labels[index], "probability": round(float(probabilities[index]), 4)})

os.makedirs("results", exist_ok=True)
pd.DataFrame(rows).to_csv("results/check_model.csv", index=False)
print()
print("Saved results/check_model.csv")
