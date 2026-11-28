# Text-to-video localization

Text-to-video localization with efficient retrieval and temporal boundary prediction,
evaluated on QVHighlights.

This standalone implementation includes data preparation, adapter training,
bucket indexing and retrieval, temporal localization, and evaluation. It does not
import the research repository or require its run directories.

The final research model achieved **33.75% validation / 33.14% test temporal mAP**.
This simplified implementation now follows that model's settings: **P=128**,
frozen **256-dimensional adapter inputs**, two cross-attention blocks, temporal
boundary prediction, and quality-aware ranking. A full GPU reproduction with
this standalone copy is still pending; the reported scores are from the research
implementation, not a new run of this copy.

## Setup

Use Python 3.10, Linux x86-64, a working NVIDIA driver, `uv`, and `curl` for downloads.
From this folder:

```bash
uv sync
```

This installs the `t2v` package and its dependencies, including PyTorch 2.9.1 with
CUDA 12.8. The configuration follows the [official uv PyTorch guide](https://docs.astral.sh/uv/guides/integration/pytorch/).
The first `uv sync` creates a `uv.lock` file; retain it to pin transitive dependencies.
No GPU training has been run as part of preparing this standalone copy.

All neural training/inference requires CUDA. K-means and bucket operations use
NumPy/scikit-learn on the CPU, as in the experiment.

## Run the full pipeline

Run these commands from this folder, in order. Every script accepts `--config`;
paths inside a config are relative to that config file.

### 1. Prepare training and validation data

```bash
uv run python scripts/prepare_data.py
```

This downloads pinned official annotations and the released feature ZIP, then
extracts the required CLIP files. To keep the downloader simple, it downloads
the **full ZIP**, including unused feature streams, before selecting CLIP files.
The ZIP stays under `data/downloads/` for later test preparation. If Drive rejects
the automated download, obtain the archive from the [QVHighlights release](https://github.com/jayleicn/moment_detr)
and supply it explicitly:

```bash
uv run python scripts/prepare_data.py --archive /path/to/features.zip
```

You can instead copy already prepared data, with no download:

```bash
uv run python scripts/prepare_data.py \
    --feature-source /path/to/qvhighlights/features \
    --annotation-source /path/to/qvhighlights/annotations
```

The feature source must contain `clip/` and `clip_text/`. The annotation source
must contain the original release files. Preparation checks the pinned annotation
hashes, feature shapes and two-second cadence. It allows one missing tail bin.

### 2. Train and evaluate the Phase 1 adapters

```bash
uv run python scripts/train_adapters.py
uv run python scripts/evaluate_adapters.py --split validation
```

The script trains both MLPs with same-video contrastive loss and cross-video
negatives. All validation queries select `runs/phase1/best.pt`. These evaluation
scores are **clip-ranking metrics**, not final temporal mAP.

### 3. Fit codebooks, index videos and generate Phase 2 candidates

```bash
uv run python scripts/fit_codebooks.py

uv run python scripts/build_index.py --split train
uv run python scripts/prepare_candidates.py --split train

uv run python scripts/build_index.py --split validation
uv run python scripts/prepare_candidates.py --split validation
uv run python scripts/evaluate_retrieval.py --split validation
```

The codebooks use 16 randomly sampled rows without replacement from each unique
**training** video. Each half has 64 centers. Indexing includes all available rows.
Candidate generation uses the same adapter and codebooks for every split, probes
128 buckets, and applies exact fallback on empty results. Ground-truth intervals
never enter candidate generation. The final scales are `[8,16,30,40,60,88]` seconds,
with at most 20 crops per query.

### 4. Train and evaluate the Phase 3 localizer

```bash
uv run python scripts/train_localizer.py
uv run python scripts/evaluate_localizer.py --split validation
```

Training uses jittered positives, retrieved crops and background crops. The model
predicts start/end scores at temporal boundaries, plus foreground and IoU quality
scores. Validation selects `runs/phase3/best.pt`, which evaluation loads by default.
Final NMS is 0.7 with at most ten predictions. Before training or inference, the
frozen video adapter transforms each frame and the frozen text adapter transforms
each query token. These 256-dimensional representations are cached in memory.
The adapters are not updated during localizer training.

### 5. Evaluate test after selecting the model on validation

```bash
uv run python scripts/prepare_data.py --splits test
uv run python scripts/build_index.py --split test
uv run python scripts/prepare_candidates.py --split test
uv run python scripts/evaluate_localizer.py --split test
uv run python scripts/evaluate_official.py --split test
```

If using local data, repeat the `--feature-source` and `--annotation-source`
options for test preparation. Codebooks are reused, not refitted on test.
The official evaluation script downloads two pinned upstream source files on its
first use, verifies their hashes and scores the saved predictions. It runs no
neural model. `evaluate_adapters.py` and `evaluate_retrieval.py` also accept `--split test`.

### 6. Search one cached query

```bash
uv run python scripts/search.py --split test
```

Add `--qid NUMBER` to select a query. Search runs the adapter, bucket retrieval,
proposal generation and localizer, then prints timestamps and scores. It uses a
cached query embedding and its known video; arbitrary new-text encoding and
raw-video playback are not included.

## Files created by the workflow

```text
data/
  annotations/                  official JSONL annotations
  features/clip/                <vid>.npz: features [T,512]
  features/clip_text/            qid<qid>.npz: pooled text and token states
  indexes/codebooks.npz          two training-fitted codebooks
  indexes/<split>.index.npz      all visual rows with bucket mappings
  candidates/<split>.candidates.jsonl
runs/
  phase1/best.pt                 selected adapter
  phase3/best.pt                 selected localizer
  evaluation/phase3/             metrics and timestamp predictions
```

No pretrained project weights are required for this workflow. The dataset and
released CLIP features must be downloaded or supplied locally. Output paths are
connected in `config.json`; training and preparation refuse to overwrite existing
model/index/candidate artifacts. Use a fresh set of output paths for another run.
If the adapter changes, rebuild codebooks, indexes, candidates and the localizer.
If proposal settings change, regenerate candidates and retrain the localizer.

## Reading order

| File in `t2v/` | Purpose |
|---|---|
| `data.py` | Feature loading, real timestamps, crops and batch padding. |
| `phase1_adapters.py` | Two MLPs and contrastive loss. |
| `alignment.py` | Phase 1 examples, training and clip-ranking evaluation. |
| `phase2_buckets.py` | Clustering, bucket assignments, inverted mapping and search. |
| `windows.py` | Proposal windows, merging and NMS. |
| `retrieval.py` | Codebook fitting, split indexing, candidate generation and evaluation. |
| `sampling.py` | Phase 3 training crop construction. |
| `phase3_localizer.py` | Cross-attention, temporal convolutions, boundary head and losses. |
| `train.py` | Phase 3 optimizer loop and validation selection. |
| `inference.py` | Batched refinement and final NMS. |
| `metrics.py` | Temporal AP and recall. |
| `workflow.py` | Final evaluation and search. |
| `runtime.py`, `prepare.py` | Configuration, CUDA setup and data preparation. |

The `scripts/` files are short entry points for these functions. `run.py` remains
an optional shortcut for Phase 3 train/evaluate/search. The model constructor
preserves the original initialization order and checkpoint parameter names;
its forward pass uses only the final boundary and quality heads.

After `uv sync`, these functions are also importable:

```python
from t2v.runtime import settings
from t2v.alignment import train as train_adapters
from t2v.retrieval import fit_codebooks, build_index, prepare_candidates
from t2v.train import train as train_localizer
from t2v.workflow import evaluate

config = settings("config.json")
# Call the functions in the same order as the scripts above.
```

## Configuration

`config.json` connects every stage. The default `localizer_features: "adapter"`
uses 256-dimensional adapted video and token features. To compare original
features, set `localizer_features` to `"clip"` and `input_dim` to `512`, then
train a new localizer in a separate output directory. Retrieval still uses the
same adapters and index. Checkpoints trained on one input space cannot be used
with the other.

Data, checkpoints, environments and generated outputs are excluded by `.gitignore`.
Dataset annotations and released features belong to their respective providers;
see the [QVHighlights project](https://github.com/jayleicn/moment_detr) for access
and usage terms. The workflow supports queries with cached embeddings and a known
video; it does not include an encoder for arbitrary new text or videos.
