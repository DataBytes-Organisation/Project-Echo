"""Split the sound files into train, val and test, and cut each into a 5 second clip.

Trims and pads clips to match what the model expects, that is, mono, 32khz, 5 seconds. 
Any recordings longer than 5 seconds are trimmed to their loudest five seconds and anything shorter are padded with silence.
"""
import os
import sys
import time
import warnings

import librosa
import numpy as np
import pandas as pd
import soundfile as sf
from sklearn.model_selection import train_test_split

SAMPLE_RATE = 32000
CLIP_SECONDS = 5
MIN_SECONDS = 1
MIN_OBSERVATIONS = 10
RANDOM_SEED = 42
ALLOWED_LICENCES = ["cc0", "cc-by", "cc-by-sa", "cc-by-nc", "cc-by-nc-sa"]  # "nd" licences forbid editing

# librosa reads .m4a files through ffmpeg and warns twice per file
# The warnings get annoying so this filters them out
warnings.filterwarnings("ignore", message="PySoundFile failed")
warnings.filterwarnings("ignore", category=FutureWarning, module="librosa")


def loudest_window(audio, length):
    """Return the stretch of audio with the most energy, checking every quarter second."""
    best_start = 0
    best_energy = -1.0
    for start in range(0, len(audio) - length + 1, SAMPLE_RATE // 4):
        energy = np.sum(audio[start:start + length] ** 2)
        if energy > best_energy:
            best_energy = energy
            best_start = start
    return audio[best_start:best_start + length]


if os.path.exists("data/dataset"):
    sys.exit("data/dataset already exists. Delete or rename it, then run again.")

# Choose the sound files to use
sounds = pd.read_csv("data/sounds.csv", dtype=str)
observations = pd.read_csv("data/observations.csv", dtype=str)
sounds = sounds.merge(observations, on="obs_id")
counts = [{"step": "Sound files", "files": len(sounds)}]

sounds = sounds[sounds["licence"].isin(ALLOWED_LICENCES)]
counts.append({"step": "Licence allows editing", "files": len(sounds)})

on_disk = [os.path.exists(os.path.join("data/sounds", f)) for f in sounds["file"]]
sounds = sounds[on_disk]
counts.append({"step": "Found in data/sounds", "files": len(sounds)})

obs_per_species = sounds.drop_duplicates("obs_id")["species"].value_counts()
keep = obs_per_species[obs_per_species >= MIN_OBSERVATIONS].index
sounds = sounds[sounds["species"].isin(keep)].copy()
counts.append({"step": f"Species with {MIN_OBSERVATIONS} or more observations", "files": len(sounds)})

# Split observations 70/15/15, strat by species
obs = sounds.drop_duplicates("obs_id")[["obs_id", "species"]]
train, rest = train_test_split(obs, test_size=0.3, stratify=obs["species"], random_state=RANDOM_SEED)
val, test = train_test_split(rest, test_size=0.5, stratify=rest["species"], random_state=RANDOM_SEED)

split_of = {}
for obs_id in train["obs_id"]:
    split_of[obs_id] = "train"
for obs_id in val["obs_id"]:
    split_of[obs_id] = "val"
for obs_id in test["obs_id"]:
    split_of[obs_id] = "test"
sounds["split"] = sounds["obs_id"].map(split_of)

print(f"Species: {len(keep)}")
print(f"Observations: train {len(train)}, val {len(val)}, test {len(test)}")
print(f"Files to process: {len(sounds)}")

# Cut and save the clips
clip_length = CLIP_SECONDS * SAMPLE_RATE
rows = []
started = time.time()
for number, (_, sound) in enumerate(sounds.iterrows(), start=1):
    clip_path = os.path.join("data/dataset", sound["split"], sound["species"].replace(" ", "_"), os.path.splitext(sound["file"])[0] + ".wav")
    clip = None
    seconds = 0.0

    try:
        audio, _ = librosa.load(os.path.join("data/sounds", sound["file"]), sr=SAMPLE_RATE, mono=True)
        seconds = len(audio) / SAMPLE_RATE
        if seconds < MIN_SECONDS:
            status = "too_short"
        elif len(audio) < clip_length:
            clip = np.pad(audio, (0, clip_length - len(audio)))
            status = "ok"
        else:
            clip = loudest_window(audio, clip_length)
            status = "ok"
    except Exception as error:
        print(f"Could not read {sound['file']} ({type(error).__name__})")
        status = "unreadable"

    if clip is not None:
        os.makedirs(os.path.dirname(clip_path), exist_ok=True)
        sf.write(clip_path, clip, SAMPLE_RATE, subtype="PCM_16")
    else:
        clip_path = ""

    rows.append({"split": sound["split"], 
                 "species": sound["species"], 
                 "clip_path": clip_path,
                 "status": status, 
                 "original_seconds": round(seconds, 2),
                 "padded": status == "ok" and seconds < CLIP_SECONDS,
                 "source_file": sound["file"], 
                 "obs_id": sound["obs_id"], 
                 "sound_id": sound["sound_id"],
                 "licence": sound["licence"]})

    if number % 500 == 0 or number == len(sounds):
        print(f"Files {number} of {len(sounds)}, {(time.time() - started) / 60:.1f} minutes")

metadata = pd.DataFrame(rows)
metadata.to_csv("data/dataset/metadata.csv", index=False)

for status in ["ok", "too_short", "unreadable"]:
    counts.append({"step": f"Result: {status}", "files": int((metadata["status"] == status).sum())})
counts.append({"step": "Clips padded with silence", "files": int(metadata["padded"].sum())})
pd.DataFrame(counts).to_csv("results/build_counts.csv", index=False)

ok = metadata[metadata["status"] == "ok"]
split_counts = ok.groupby(["species", "split"]).size().unstack(fill_value=0)
split_counts = split_counts.reindex(columns=["train", "val", "test"], fill_value=0)
split_counts.to_csv("results/split_counts.csv")

print()
for row in counts:
    print(f"{row['step']}: {row['files']}")
print(f"Clips: train {split_counts['train'].sum()}, val {split_counts['val'].sum()}, test {split_counts['test'].sum()}")

empty = split_counts[(split_counts["val"] == 0) | (split_counts["test"] == 0)]
if len(empty) > 0:
    print(f"Warning: {len(empty)} species have no val or test clips. See results/split_counts.csv")
print("Saved data/dataset/metadata.csv, results/build_counts.csv and results/split_counts.csv")
