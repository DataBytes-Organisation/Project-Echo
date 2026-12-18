# WS3 confidence calibration

This experiment fits one temperature for the production EfficientNetV2 TFLite
model. The recorded `srv77` run matched 710 of the 737 clips in the
[T2 held-out manifest](../heldout_manifest.csv) to `cleaned_dataset.zip` by
SHA-256. Seed `42` split the clips by model label into 355 fit and 355 eval
clips. The script re-creates the stratification from the listed files and
checks both assignments before inference.

| Evaluation metric | Before | After |
| --- | ---: | ---: |
| Top-label ECE (15 bins) | 6.555% | 2.973% |
| Top-1 accuracy | 96.06% | 96.06% |

`T = 0.7347` was fitted by minimizing multiclass negative log-likelihood on
`fit.csv`. The reported metrics use `eval.csv`. Each list includes the seed,
manifest path, model label, ZIP member and content hash. `results.json` retains
the original run and its provenance, including hashes from the original
matching step and the comparison to the archived baseline predictions.

## Reproduce

Get `cleaned_dataset.zip` from Teams → T2 2026 → Sprint 2 → Engine. Use the
production model in this repository and Python 3.12 on Linux. Install the
package versions from the recorded run, then run from the repository root.

```sh
python -m pip install ai-edge-litert==2.4.1 librosa==0.11.0 numpy==2.5.5 scipy==1.18.1
python -m src.prototypes.engine.evaluation.temperature_scaling.run_project_calibration \
  --dataset-zip /path/to/cleaned_dataset.zip \
  --output .data/ws3/temperature_scaling.json
```

The command verifies the model and clip hashes, reuses production audio
preprocessing, fits on the published fit split, and writes a fresh metrics
JSON. ECE and Brier use [Vu Hoang Lam’s T2 implementation](https://github.com/DataBytes-Organisation/Project-Echo/pull/966).

The T2 list was reconstructed. Overlap with model-training clips or other
segments of the same recording remains unverified. These scores use the model’s
123 output labels, including `spodov` and `Spilopelia chinensis` as separate
labels for Spotted Dove. See the [model card](../../../../production/engine/models/efficientnetv2/MODEL_CARD.md).
