# Model card: EfficientNetV2 TFLite

This is the model the Engine uses right now to classify animal sounds.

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

We found two different numbers:

- **87.2%** (macro F1 0.843) on the original 1,732-file test set. This comes from `_trained_models/training_metrics.json` next to the training notebook.
- **95.52%** top-1 (98.10% top-3) on 737 files. This is the "96%" that gets quoted. It comes from Praveen's T2 re-evaluation in `src/prototypes/engine/evaluation/`.

We don't think either number should be taken at face value yet. Since the original test list wasn't saved, Praveen had to rebuild it by re-running the split, so some of those 737 files might have been in the training set. Also, the files are short segments cut from longer recordings, and the split was done per segment, so pieces of the same recording can end up in both train and test. That usually makes the accuracy look better than it really is.

Testing on recordings the model has never seen at all is still to do (WS4).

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
- **The confidence scores aren't calibrated yet** (WS3), so a high confidence doesn't necessarily mean the prediction is right.
- **The IoT device currently records 3 s at 16 kHz.** We haven't measured how much accuracy that costs yet (WS4).
- **`echo_engine.json` still has settings from an older pipeline** (48 kHz, `AUDIO_WINDOW`) that this model doesn't use. Don't rely on those.
