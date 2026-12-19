# Model card: EfficientNetV2 TFLite

This is the model the Engine uses right now to classify animal sounds.

> **It doesn't work on real recordings.** On 3,637 iNaturalist recordings from Victoria, covering 40 species it was trained on, its first guess was right 3.0% of the time. Please don't quote the older 87% or 96% figures as its real accuracy, and treat this model as a baseline only.

## The basics

The model file is `efficientnetv2_project_echo.tflite` (about 85 MB) in this folder. The Engine loads it when `ACTIVE_INFERENCE_MODEL` in `echo_engine.json` is set to `efficientnetv2_tflite`, which is the default.

It's an `efficientnetv2_rw_s` model that was trained in PyTorch and then converted to ONNX and then to TFLite. It was added to the repo on 5 August 2026 (commit `e590016b`). The training notebook is in `.delete/archive/Prototypes/engine/torch_impl/Integrate_EfficientNetV2_Engine/project_echo_train_save_efficientnetv2.ipynb`.

## What it expects as input

The settings are in `preprocess_config.json`, but in short:

- 5 seconds of mono audio at 32 kHz. Longer clips get cut to the first 5 seconds, shorter ones get padded with silence.
- The audio is turned into a mel spectrogram with 128 bands, covering 20 Hz to 14 kHz, then standardised.
- The final input shape is `(1, 1, 128, 313)`.

If you send audio at a different sample rate, the Engine resamples it to 32 kHz. Anything below 32 kHz loses some of the high frequencies the model was trained on.

## How it was trained

The model was trained on audio folders on the trainer's own machine (`src/Prototypes/data/data_files`), with one folder per species. The files were split 80/20 into train and test with `random_state=42`, giving 6,927 training files and 1,732 test files. It was trained for only 3 epochs, with a batch size of 16 and a learning rate of 1e-4.

The list of which files ended up in train and which in test was never saved.

## How accurate is it?

### On real recordings

In December 2026, Jack tested the model on research-grade iNaturalist recordings from Victoria, which means the iNaturalist community agreed on the species. He took the loudest 5 seconds of each recording at 32 kHz and ran it through the Engine's own preprocessing and this TFLite file. The full method, scripts and report are in `docs/research/RealWorldEvaluation/`.

| Measure | Result |
|---|---|
| Clips scored | 3,637 (40 species the model knows) |
| Top-1 | 3.0% (108 clips) |
| Top-5 | 12.5% |
| Top-1 by chance (1 in 123) | 0.8% |
| Species with 0% top-1 | 29 of 40 |

Three things stand out:

- **Most predictions land on the same five labels.** 87.4% of first guesses were `spodov`, `sheowl`, `jabwar`, `wiltur` or `brant`.
- **High confidence doesn't help.** 731 clips (20.1%) scored 0.70 or more, which is the HMI's display threshold, and only 5.9% of those were right. At 0.80 it was 7.0%.
- **Many common Victorian birds are missing.** The dataset has 138 species, and only 40 of them match a label in the model.

Jack's report scores `spodov` and `Spilopelia chinensis` separately, so 27 Spotted Dove clips predicted as `spodov` count as wrong. That doesn't change the picture.

### On the older test sets

- **87.2%** (macro F1 0.843) on the original 1,732-file test set. This comes from `_trained_models/training_metrics.json` next to the training notebook.
- **95.52%** top-1 (98.10% top-3) on 737 files. This is the "96%" that gets quoted. It comes from Praveen's T2 re-evaluation in `src/prototypes/engine/evaluation/`.

These numbers don't tell us how the model does on new recordings:

- Most of the files are short segments cut from longer recordings, and the split was done per segment. Pieces of the same recording can end up in both train and test.
- The original test list wasn't saved, so Praveen had to rebuild it by re-running the split. Some of the 737 files might have been in the training set.

### Why we think it fails

The model has probably learned the format of the clips instead of the animal sounds. In the 737-file list (`heldout_manifest.csv`):

- 662 files are segments of 2 seconds or less, so they always get padded with silence.
- All 50 files for the five eBird labels are Xeno-canto recordings that weren't cut into segments.

So "no silence at the end" may be enough for the model to pick one of those five labels, and most real recordings have no silence at the end. We haven't confirmed this against the training data, because we don't have access to it.

## The labels

`class_mapping.json` has 123 labels. Most of them are scientific names, but the last five are eBird species codes. They end up at the end because the label encoder sorts uppercase names before lowercase ones.

| Index | Label | What it is |
|---|---|---|
| 118 | `brant` | Brant (*Branta bernicla*) |
| 119 | `jabwar` | Japanese Bush Warbler (*Horornis diphone*) |
| 120 | `sheowl` | Short-eared Owl (*Asio flammeus*) |
| 121 | `spodov` | Spotted Dove (*Spilopelia chinensis*) |
| 122 | `wiltur` | Wild Turkey (*Meleagris gallopavo*) |

## Things to watch out for

- **Spotted Dove appears twice**, as `spodov` and as `Spilopelia chinensis`. So there are really 122 species, not 123. When you score the model, count both labels as the same species.
- **The confidence scores aren't calibrated** (WS3). On real recordings, temperature scaling found no usable temperature, because the model is wrong too often. Don't use confidence to filter its predictions.
- **The IoT firmware on `main` still records 3 s at 16 kHz.** The IoT team is moving it to 5 s at 32 kHz, which is what this model expects.
- **`echo_engine.json` still has settings from an older pipeline** (48 kHz, `AUDIO_WINDOW`) that this model doesn't use. Don't rely on those.
