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

## Offline calibration for another model

The Python API exposes `fit(batch)` and `evaluate(batch, artifact)` in
`calibration.py` and requires only NumPy and SciPy. The following JSON is a
complete synthetic fit batch. Supply an eval batch with the same schema,
`split: "eval"`, and disjoint source recording IDs. Each ID must identify
the original recording across segments and splits. Labels index the ordered
class names from zero. The producer must verify that each row contains
pre-softmax logits from an exclusive multiclass output head. Values alone
cannot establish this. Probability and multilabel declarations are rejected.

```json
{"task":"exclusive_multiclass","score_type":"raw_logits","split":"fit",
 "model":"demo","model_version":"weights-v1","classes":["a","b"],
 "source":"synthetic-example","recording_groups":["r1","r2","r3","r4"],
 "logits":[[2,0],[2,0],[2,0],[2,0]],"labels":[0,0,0,1]}
```

From the checkout root, use fresh output paths:

```sh
python -m src.prototypes.engine.evaluation.temperature_scaling.calibration fit fit.json artifact.json
python -m src.prototypes.engine.evaluation.temperature_scaling.calibration eval eval.json artifact.json report.json
```

The artifact stores T, the model identity and version, class order, fit source,
recording IDs, UTC timestamp and SHA-256 of the canonical JSON batch. Eval
checks the model contract and recording overlap, then reports baseline (T=1)
and fixed-T top-label ECE (15 bins), multiclass Brier (sum across classes),
NLL and Top-1 (`accuracy`). This CLI replays supplied logits. The archived
audio command above runs inference. The production service does not load
these offline artifacts.

### Historical revision and Spotted Dove scoring

In the original run record, `model_commit` (`bcfa871`, 27 September 2026) is
the reference source revision used to identify the model and preprocessing.
It is neither the calibration run date (2 December 2026, Melbourne time)
nor the date the model was merged. The model SHA-256 identifies the exact
weights. The production preprocessing function has the same Python syntax
tree at that reference revision and in this PR's baseline.

Spotted Dove has two output labels, `spodov` and `Spilopelia chinensis`.
It accounts for **5 of 355 evaluation clips (1.4%)**: five `spodov` and zero
`Spilopelia chinensis`. The fit split contains six clips across the two
labels (five and one, respectively). The published results score the two
labels separately, so predicting the other label for the same species can
count as an error. No species-level remapping was applied to those results.

The 710 clips form a regression reference. Final iNat evaluation requires a
confirmed held-out set and independent fit data. Freeze T before evaluation.

### Exploratory iNaturalist run (16 Dec 2026)

This run used the 4 December shared snapshot (13,205 labeled audio rows), not
the later 16,099-clip report dataset or the team's frozen evaluation manifest.
It matched Victoria species-level observations to exact model class names,
kept at most one recording per observation and eight observations per species
per split, and used deterministic observation-level assignment. There were
279 fit and 279 evaluation recordings across 42 species, with zero shared
observation IDs or SHA-256 hashes of decoded audio windows. The production
EfficientNetV2 weights were unchanged (SHA-256 prefix `81169b25`). Inference
used the first five seconds and production preprocessing.

On this exploratory split, fit NLL had no finite positive temperature optimum:
its derivative with respect to inverse temperature was positive at zero.
The fitter therefore emitted no calibration artifact. The held-out baseline
at T=1 was Top-1 3/279 (1.08%), mean confidence 50.56%, ECE 50.13%, and
multiclass Brier 1.3548. There are no post-calibration metrics and no change
to Engine behavior. These are diagnostic results on the shared snapshot,
not an evaluation of the final WS1 model or a replication of Jack's result.
