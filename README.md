# Hand-Washing Motion Recognition from Hand Keypoints

This project classifies short video segments into six hand-washing motions and one
other/incorrect category. It uses MediaPipe hand landmarks, geometric and motion
features, and recurrent neural networks trained on the METC dataset.

[Methodology](#methodology) · [Dataset](#dataset) · [Installation](#installation) · [Usage](#usage) · [Results](#experimental-results) · [Demo](#demo) · [Limitations](#limitations-and-future-work)

## Overview

Hands often overlap during washing. A landmark detector can lose one hand just
when the interaction between the two hands is most informative. This repository
investigates two questions:

1. How do hand shape, motion, and spatial relationships affect recognition with
   gated recurrent units (GRUs) and long short-term memory networks (LSTMs)?
2. How much missing data can short-gap interpolation recover, and how does
   reconstruction error change with gap length?

The prediction unit is a **48-frame window**. The system does not assign a
hygiene score or verify that a complete washing procedure was performed.

### Key contributions

- A participant-disjoint evaluation pipeline with explicit checks for overlap,
  segment continuity, non-finite features, and inconsistent window sizes.
- A six-run comparison of GRU and LSTM classifiers across three feature sets,
  with [saved notebook outputs](notebooks/kaggle_train.ipynb).
- A paired interpolation study that preserves original detection masks and
  window indices across eight thresholds. Artificial masking measures
  reconstruction error against observed landmarks.

## Methodology

```text
METC video + annotations
  → MediaPipe hand landmarks and detection confidence
  → participant split and contiguous labeled segments
  → bounded interpolation and frame-level features
  → overlapping windows and training-only standardization
  → GRU or LSTM → seven class logits per window
```

### Landmark processing

Each detected hand contributes 21 landmarks with x, y, and z coordinates.
A new segment starts at a video boundary, a frame-index discontinuity, or a
label change. Within a segment, linear interpolation uses timestamps and
requires observed landmarks on both sides of the gap. The opposite hand must
have been directly detected in **every missing frame**. The default limit is
0.25 seconds, or four missing frames at 16 FPS.

Seven base features accompany every feature set: two original detection flags,
two interpolation flags, two confidence scores, and a flag indicating whether
both hands are usable after interpolation.

| Feature group | Information represented |
| --- | --- |
| Shape | Hand-normalized landmarks, bone vectors, and within-hand distances |
| Motion | Velocities, speeds, directions, and changes in hand relationships |
| Relation | Relative hand geometry, palm orientation, and cross-hand distances |

### Temporal classification

The default window spans 48 frames (3 seconds) and advances by 4 frames
(0.25 seconds). Training and evaluation exclude windows extending into the
0.5-second margin at either end of a labeled segment. The scaler fits only
training frames, using validity masks for the corresponding features.

The classifier accepts a tensor of shape `(batch, 48, features)`. The main
experiments pass the final recurrent hidden state through dropout and a linear
layer with seven outputs. Training uses AdamW, class-weighted cross-entropy,
a plateau-based learning-rate scheduler, and validation Macro-F1 for checkpoint
selection.

| Setting | [Default CLI](configs/training.yaml) | [Recorded ablation](notebooks/kaggle_train.ipynb) |
| --- | ---: | ---: |
| Recurrent unit | GRU | GRU or LSTM |
| Layers × hidden units | 2 × 128 | 1 × 64 |
| Dropout | 0.30 | 0.40 |
| Learning rate | 0.001 | 0.0003 |
| Weight decay | 0.0001 | 0.001 |
| Label smoothing | 0 | 0.05 |
| Batch size / maximum epochs | 128 / 50 | 128 / 50 |
| Early stopping patience | 7 epochs | 10 epochs |

The ablation notebook overrides [training_regularized.yaml](configs/training_regularized.yaml).
Running the CLI defaults will therefore train a different model. An optional
[attention configuration](configs/training_attention.yaml) uses learned temporal
pooling and layer normalization.

## Dataset

The source is the [METC dataset on Zenodo](https://doi.org/10.5281/zenodo.5808789).
The local W48/S4 validation report covers **211 videos from 72 participants**.
The pipeline combines the two original CSV partitions and assigns participants
to new splits. Each participant belongs to exactly one split.

| Training | Validation | Test | Split seed |
| ---: | ---: | ---: | ---: |
| 50 participants | 11 participants | 11 participants | 42 |

| ID | Motion |
| ---: | --- |
| 0 | Other or incorrect hand-washing movement |
| 1 | Palm to palm |
| 2 | Palm over the back of the opposite hand, fingers interlaced |
| 3 | Palm to palm, fingers interlaced |
| 4 | Backs of fingers against the opposing palm |
| 5 | Rotational rubbing of the thumb |
| 6 | Rubbing fingertips against the opposite palm |

The extraction script maps annotation code 7 to 0 before majority voting.
The preprocessing pipeline expects CSV labels in the range 0–6.

### Required inputs

Raw videos, landmark CSVs, the local metadata snapshot, model weights, and
generated reports are not distributed with the source code. Prepare only the
inputs needed for your starting point.

| Starting point | Required files |
| --- | --- |
| Raw video extraction | METC videos and annotations, plus `outputs/hand_landmarker.task` |
| Preprocessing | `data/train_hand_keypoints.csv`, `data/test_hand_keypoints.csv`, and `artifacts/preprocessing_w48_s4/zenodo_statistics.csv` |
| Training from prepared data | `features.parquet`, `window_index.parquet`, `feature_manifest.json`, and `validation_report.json` in one directory |
| Inference | A GRU `best_model.pt`, its matching `scaler.npz`, the Hand Landmarker model, and a video |

> **Reproducibility constraint:** The audit reads a local 211-row metadata
> snapshot with MD5 `c6072004ac085e49083404651210a7a0`. It does not download
> or reconstruct this snapshot. Earlier project documentation identifies
> `2021-08-12_08-50-43-59-3.mp4` as absent from the local subset. A fresh
> Zenodo download may differ. Verify the video list and file contents before
> using a different snapshot. The current repository alone cannot reproduce
> this input byte for byte.

## Repository structure

```text
hand-washing-keypoint/
├── configs/                         # Preprocessing and GRU configurations
│   └── w16/                         # Legacy 16-frame training configurations
├── scripts/
│   └── separate_frames.py           # METC annotations, frames, and landmarks
├── src/
│   ├── config.py                    # YAML loading and path resolution
│   ├── dataset_metadata.py          # Metadata audit and participant splits
│   ├── imputation.py                # Bounded timestamp-based interpolation
│   ├── normalization.py             # Hand geometry and normalization
│   ├── feature_engineering.py       # Segmentation and feature extraction
│   ├── sequence_builder.py          # Window indexing
│   ├── pipeline.py, validation.py   # Preprocessing stages and integrity checks
│   ├── training_data.py             # Feature selection, scaling, and folds
│   └── training.py                  # GRU, training loop, metrics, checkpoints
├── experiments/interpolation/       # Threshold comparison and masking scripts
├── notebooks/
│   ├── kaggle_train.ipynb           # GRU/LSTM feature ablation with outputs
│   └── kaggle_interpolation.ipynb   # LSTM threshold-selection protocol
├── tests/                           # Unit and integration tests
├── run_pipeline.py                  # Preprocessing CLI
├── train.py                         # GRU training and evaluation CLI
├── summarize_cv.py                  # Aggregate five validation folds
├── demo.py                          # Offline video inference
└── requirements.txt                 # Python dependencies
```

## Installation

The commands below use Python 3.11. Run them from the repository root after
cloning. The default training configuration requires a CUDA-capable GPU and
a compatible PyTorch build. For CPU training, set `training.device` to `cpu`
in a separate YAML configuration and pass its path with `--config`.

```bash
git clone https://github.com/maiduyen05/hand-washing-keypoint.git
cd hand-washing-keypoint
```

**Windows PowerShell**

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Linux or macOS**

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

Install the [dependencies](requirements.txt) and check GPU availability:

```bash
python -m pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

## Usage

### 1. Extract keypoints from video

Skip this step if the two keypoint CSVs are available. Place the MediaPipe
Hand Landmarker task file at `outputs/hand_landmarker.task`. Replace
`path/to/metc` with the directory containing `Interface_number_1` through
`Interface_number_3`, preserving their video and annotation subdirectories.

```bash
python -m scripts.separate_frames --input "path/to/metc" --landmarker outputs/hand_landmarker.task
```

The script writes CSVs to `data/` and JPEG frames to `data/frames/`. It refuses
to overwrite existing CSVs. After an interrupted run, check for incomplete
files. Use a new `--output` directory and update the CSV paths in
[preprocessing.yaml](configs/preprocessing.yaml) if necessary.

### 2. Data preprocessing

Place the [required metadata](#required-inputs) in the configured output
directory before running the audit. Execute the stages in order:

```bash
python run_pipeline.py audit
python run_pipeline.py split
python run_pipeline.py prepare
python run_pipeline.py validate
```

| Stage | Main outputs under `artifacts/preprocessing_w48_s4/` |
| --- | --- |
| Audit | `dataset_manifest.csv`, `audit_report.json` |
| Split | `split_manifest.csv`, `fold_manifest.csv` |
| Prepare | `features.parquet`, `window_index.parquet`, `feature_manifest.json` |
| Validate | `validation_report.json` |

Confirm that `valid` and `prepared_data.prepared` are both `true`. The window
index references rows in the feature table so overlapping windows do not
duplicate stored features.

### 3. Training

Train a GRU with all three feature groups. Use a fresh output directory for
each experiment. Repeating the same command resumes an interrupted run when
a compatible checkpoint is present.

```bash
python train.py --data-dir artifacts/preprocessing_w48_s4 --output-dir outputs/gru_model --resume auto
```

Use `--groups shape motion` to select the 334-feature input. Choose a matching
configuration from [configs/w16](configs/w16) only for 16-frame artifacts.

For the six-run comparison, open [kaggle_train.ipynb](notebooks/kaggle_train.ipynb),
attach the prepared files as a private Kaggle dataset, and adjust the dataset
path and source checkout. The recorded run used commit `b6c4408` and a Tesla T4.
**Set `RUN_FINAL_TEST = False` before running the notebook for model development.**
The saved final cell enables test evaluation for all six configurations.

### 4. Evaluation

Use validation Macro-F1 to choose the model. After fixing the configuration,
evaluate its best saved weights without another training epoch:

```bash
python train.py --data-dir artifacts/preprocessing_w48_s4 --output-dir outputs/gru_model --resume auto --evaluate-only --evaluate-test
```

Use the same configuration and feature groups as in training. Evaluation
requires a resumable `last_checkpoint.pt`. The run directory also contains
`history.csv`, `result.json`, `best_model.pt`, and `scaler.npz`.

For five-fold cross-validation, run training once per `--fold` value from 0
through 4 with a separate output directory for each. Fold training excludes
the original test participants and rejects `--evaluate-test`. Aggregate the
five validation results with:

```bash
python summarize_cv.py outputs/fold_0 outputs/fold_1 outputs/fold_2 outputs/fold_3 outputs/fold_4 --output-dir outputs/cv
```

### 5. Inference

The [offline demo](demo.py) accepts a single MP4 or a directory of videos.
Use 16 FPS input for the default configuration. Keep the matching scaler next
to the GRU checkpoint and use the same preprocessing settings as in training.

```bash
python demo.py --input outputs/demo --model outputs/gru_model/best_model.pt --landmarker outputs/hand_landmarker.task
```

### 6. Interpolation study

Start with validated W48/S4 artifacts. The scripts regenerate results under
`artifacts/interpolation_w48_s4/` and `outputs/interpolation/`. Preserve previous
runs before reusing those paths.

```bash
python -m experiments.interpolation.prepare_interpolation
python -m experiments.interpolation.interpolation_stats
python -m experiments.interpolation.artificial_masking
python -m experiments.interpolation.package_interpolation
```

The preparation script checks that the original masks and window indices
match across thresholds. To redraw the same target frame across gap lengths
from saved trials, run:

```bash
python -m experiments.interpolation.artificial_masking --overlay-only
```

Use `artifacts/kaggle_interpolation_w48_s4.zip` with the
[interpolation notebook](notebooks/kaggle_interpolation.ipynb). It holds the
LSTM architecture fixed, selects the threshold by validation Macro-F1, breaks
ties in favor of the shorter gap, and evaluates the selected setting and
zero-interpolation baseline on test.

### Tests

```bash
python -m pytest -q
```

Some integration tests look for legacy artifacts in `artifacts/preprocessing/`
and skip when those files are unavailable.

## Experimental results

### Architecture and feature ablation

The following **window-level** scores come from the saved outputs of cells 4B
and 8 in [kaggle_train.ipynb](notebooks/kaggle_train.ipynb). They describe
one participant split. The local W48/S4 validation report records 220,515
frame rows and 35,112 candidate windows before reaction-margin filtering.

| Model | Feature groups | Inputs | Best epoch | Validation Macro-F1 | Test Macro-F1 | Test accuracy |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| GRU | Shape | 277 | 10 | 0.6473 | 0.6835 | 0.6796 |
| LSTM | Shape | 277 | 8 | 0.6492 | 0.6964 | 0.6920 |
| GRU | Shape + motion | 334 | 6 | 0.6500 | 0.7235 | 0.7097 |
| LSTM | Shape + motion | 334 | 14 | 0.6678 | 0.6944 | 0.6879 |
| GRU | Shape + relation + motion | 470 | 9 | 0.6515 | 0.7160 | 0.7131 |
| LSTM | Shape + relation + motion | 470 | 8 | **0.6692** | 0.7045 | 0.7058 |

The full-feature LSTM ranked first on validation. Adding relation features
to shape and motion increased its validation Macro-F1 by 0.0014. The GRU
with shape and motion had the highest observed test Macro-F1 (0.7235).
Because the historical notebook evaluated all six models on test, this
ranking is descriptive. Selecting a model by that ranking would reuse the
test set for model selection.

### Interpolation coverage and reconstruction error

The two measurements below answer different questions. **Recovery** is the
percentage of 125,377 training and validation frames with exactly one detected
hand for which interpolation restored the other hand. **Mean Euclidean error**
(MEE) measures the distance between reconstructed and observed landmarks in
normalized image coordinates (x, y) on 200 artificially masked samples per
gap length. The recovery column uses a maximum gap, while the error column
uses a gap of exactly that length.

| Seconds | Frames at 16 FPS | Recovery | MEE |
| ---: | ---: | ---: | ---: |
| 0 | 0 | 0.00% | N/A |
| 0.0625 | 1 | 7.33% | 0.00993 |
| 0.125 | 2 | 14.89% | 0.01279 |
| 0.25 | 4 | 28.11% | 0.01675 |
| 0.375 | 6 | 37.96% | 0.02023 |
| 0.5 | 8 | 45.34% | 0.02339 |
| 0.75 | 12 | 55.53% | 0.02824 |
| 1.0 | 16 | 61.56% | 0.03251 |

These values come from local `detection.csv`, `recovery.csv`, and
`masking_error.csv` reports generated by the [interpolation scripts](experiments/interpolation).
The CSVs are excluded from Git. Longer gaps increased both coverage and
reconstruction error. The interpolation notebook contains no saved classifier
scores, so these measurements do not establish an optimal threshold for
recognition.

## Demo

The [inference command](#5-inference) renders hand landmarks, the predicted
class, and its confidence on CPU. The display updates at the end of each
window and holds the prediction until the next stride. Matching reference
labels are shown when available through `--labels`.

With directory input and the default output settings, annotated MP4 files and
`runtime.json` are written to `outputs/visualized/`. Example recordings are
local and are not included in the public repository. The demo accepts GRU
checkpoints only.

## Limitations and future work

- **Evaluation boundaries.** Training and evaluation windows stay within
  labeled segments. The demo processes continuous video without true
  boundaries. Evaluating transition frames separately would quantify this gap.
- **Missing observations.** Artificial masking starts from visible hands.
  Natural occlusion can occur during different motions, and sampled windows
  may overlap. A manually annotated occlusion subset would help measure bias.
- **Uncertainty.** The reported comparison lacks repeated-seed estimates and
  aggregated fold scores. Repeating the ablation across participant folds
  would help assess the small differences between feature sets.
- **Reproducibility.** A versioned metadata preparation recipe and an exact
  dependency lockfile would make the historical runs easier to reproduce.

## References and project resources

- [METC dataset, Zenodo, DOI 10.5281/zenodo.5808789](https://doi.org/10.5281/zenodo.5808789)
- [MediaPipe Hand Landmarker for Python](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker/python)
- PyTorch recurrent layers: [GRU](https://docs.pytorch.org/docs/stable/generated/torch.nn.GRU.html) and [LSTM](https://docs.pytorch.org/docs/stable/generated/torch.nn.LSTM.html)

## Contributors and license

See the [GitHub contributor history](https://github.com/maiduyen05/hand-washing-keypoint/graphs/contributors)
for code contributions. No project license is included in this repository.
Consult the dataset record for the terms governing the METC data.
