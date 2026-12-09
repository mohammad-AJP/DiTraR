# DiTraR

Reproduction code for **DiTraR: video corpus moment retrieval with an energy ensemble and transcript verification**. Given a natural-language query, the system ranks video/time-interval pairs in the TVR corpus.

This release contains the final witness-interval scorer, the four-member energy ensemble, the frozen transcript verifier, and their preprocessing, training, and evaluation code. Earlier exploratory reranking methods and their experiments are excluded.

## Reported results

TVR official validation: **10,895 queries / 2,179 videos**. Values are percentages.

| System | R@1, IoU 0.5 | R@1, IoU 0.7 | R@10, IoU 0.5 | R@100, IoU 0.5 | VR@1 |
|---|---:|---:|---:|---:|---:|
| Single scorer | 20.23 | 11.07 | 44.30 | 63.26 | 42.47 |
| Single scorer + verifier | 22.58 | 12.25 | 46.87 | 63.26 | 49.76 |
| Four-member ensemble | 22.83 | 12.76 | 47.81 | 66.69 | 45.56 |
| **DiTraR: ensemble + verifier** | **24.36** | **13.55** | **49.36** | **66.69** | **51.49** |

On Dev-Test, DiTraR obtains **23.98 / 13.29** R@1 at IoU 0.5 / 0.7. Full recorded metrics, query-type breakdowns, ensemble subsets, verifier-weight selection, and paired video-cluster bootstrap intervals are in [`expected_results/`](expected_results/). These are reference results, not outputs generated when installing this release.

## Checkpoints and reproduction artifacts

**[Checkpoint downloads — coming soon](docs/CHECKPOINTS.md).** The checkpoint archive has not yet been uploaded. This link documents its required contents and will be updated with the external download URL. No checkpoints or feature tensors are stored in Git.

The artifact bundle must contain the matching PCA basis, subtitle/speaker embeddings, query programs, final scorer weights, and saved verifier probabilities. It also contains published predictions for checking the metrics without a GPU. The preprocessing assets matter: independently refitting PCA can rotate its basis, making it incompatible with the trained scorers.

Two reproduction routes are supported:

1. **Evaluate released weights:** download the artifact bundle when available, obtain TVR inputs, build the remaining feature stores, and run frozen inference. Saved verifier readings can replace the expensive LLM step.
2. **Retrain the method:** download TVR inputs and pretrained encoder/parser weights, build all caches, train the four scorers, and rerun inference. This route does not require our checkpoint download. Training and LLM execution can vary across hardware/software, so it is not a promise of bit-identical scores.

## Installation

Use **Linux, Python 3.11.8 or newer within 3.11, and an NVIDIA CUDA GPU**. The experiments used an H100. The 27B verifier was run on an H100 with enough memory for its weights and KV cache; CPU-only inference and smaller GPUs have not been validated. Plan for substantial disk space for the feature releases, model downloads, and generated caches; the original workspace occupied about 106 GiB, excluding the separately stored verifier environment/model.

Retrieval/preprocessing and verification used **different environments**. Install them separately; do not combine their requirements files.

```bash
git clone https://github.com/mohammad-AJP/DiTraR.git
cd DiTraR

# Retrieval, preprocessing, training, evaluation, and tests.
python3.11 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip install -e .

# Needed only to generate new transcript readings.
python3.11 -m venv .venv-verifier
.venv-verifier/bin/python -m pip install --upgrade pip
.venv-verifier/bin/python -m pip install -r requirements-verifier.txt
.venv-verifier/bin/python -m pip install -e .
```

[`requirements.txt`](requirements.txt) pins the retrieval stack used in the runs (PyTorch 2.9.1/CUDA 12.8 and Transformers 4.57.3). [`requirements-verifier.txt`](requirements-verifier.txt) pins the separately observed verifier stack (vLLM 0.33.0, PyTorch 2.14.0, Transformers 5.20.2). Package dependencies are installed transitively by pip. A compatible NVIDIA driver is required; it is not installed by pip. The recorded environments and model revisions are documented in [`manifests/`](manifests/).

Run commands below from the repository root. Generated files default to `data/tvr/`, `cache/`, `runs/`, `work/`, and `results/`; all are ignored by Git. You can relocate them with `DITRAR_DATA`, `DITRAR_CACHE`, `DITRAR_RUNS`, `DITRAR_WORK`, and `DITRAR_RESULTS`. Set these variables **before** starting Python, and use the same values for every stage of a run.

## 1. Obtain the TVR data and released features

The method uses **precomputed features and timed subtitles**, not raw videos. Obtain them from their original providers:

- [TVR annotations, durations, and subtitle source](https://github.com/jayleicn/TVRetrieval/tree/master/data).
- [CLIP feature release](https://drive.google.com/file/d/1RVG3qIy-nf9XdalMw8wpmWNSPcnOAaNK/view).
- [ResNet/SlowFast feature release](https://drive.google.com/file/d/1DFnMNH-oi6-cZbl1coXqa_KjtsIsObxG/view).

```bash
# Annotations and subtitles only.
.venv/bin/python scripts/download_data.py

# Also download and extract both large feature archives.
.venv/bin/python scripts/download_data.py --features
```

If Google Drive refuses an automated download, download the archives in a browser, extract them, and arrange these paths:

```text
data/tvr/
  official_train.jsonl
  official_val.jsonl
  video2dur_idx.json
  tvqa_preprocessed_subtitles.jsonl
  mssl/FeatureData/new_clip_vit_32_tvr_vid_features.hdf5
  tvr_feature_release/video_feature/resnet_slowfast_1.5/
    data.mdb
```

`DITRAR_DATA` can point to an existing directory with this layout. The feature archive contains other inputs that this release does not use. The downloaded annotation/subtitle hashes are checked against [`manifests/data_checksums.json`](manifests/data_checksums.json). Observe the original providers' data/model licenses and retain their attribution; they are not relicensed by this repository.

## 2. Prepare inputs

### With the released artifact bundle

Download and extract the external archive into this checkout, as described in [the artifact instructions](docs/CHECKPOINTS.md), **before** preprocessing. The default paths are expected during extraction.

```bash
.venv/bin/python scripts/prepare.py
```

This builds the CLIP and ResNet/SlowFast stores and applies the **saved PCA basis**. It reuses the bundle's subtitle/speaker features and query programs rather than regenerating them. Initial model loading may download CLIP/BGE tokenizers and configurations; their revisions are pinned.

### Entirely from scratch

Use empty output directories when retraining instead of mixing new models with published preprocessing assets:

```bash
export DITRAR_CACHE="$PWD/cache-retrain"
export DITRAR_RUNS="$PWD/runs-retrain"
export DITRAR_WORK="$PWD/work-retrain"
export DITRAR_RESULTS="$PWD/results-retrain"

.venv/bin/python scripts/prepare.py --from-scratch
```

Preprocessing converts the released features to float16 stores, fits the two PCA projections using only `train_fit` videos, encodes subtitles and speaker names with BGE, builds a name lexicon, and generates typed and ordinary query probes with Stanza. Encoder and parser weights are downloaded on first use; internet access is needed for that step. Stanza uses English `default_accurate` processors `tokenize,mwt,pos,lemma,depparse`. The saved query programs in the artifact bundle preserve the exact parses used by the published models; regenerated parses may differ when parser resources change.

The committed [`manifests/split_ids.json`](manifests/split_ids.json) fixes every query/video identity. Do not regenerate the splits.

| Code name | Paper name | Queries | Role |
|---|---|---:|---|
| `train_fit` | Development training | 76,620 | Train development scorers |
| `dev_select` | Dev-Tune | 5,385 | Select ensemble size and verifier weight |
| `dev_confirm` | Dev-Test | 5,170 | Development comparison |
| `official_train_full` | Full training | 87,175 | Train final validation scorers |
| `official_val` | Validation | 10,895 | Evaluate frozen final system |

The three development cohorts are separated by source episode. Official validation shares source episodes with official training. Earlier scorer development consulted validation and Dev-Test informed previous investigations; those splits are not claimed to be untouched throughout the entire research history. The final ensemble/verifier settings were selected on Dev-Tune. No held-out TVR test result is claimed.

## 3. Train the scorers (skip when using released weights)

```bash
# Four models on train_fit, followed by their development evaluation.
.venv/bin/python scripts/train.py --split dev

# Four models on official_train_full, using the frozen configurations.
.venv/bin/python scripts/train.py --split val

# Equivalent: train both sets.
# .venv/bin/python scripts/train.py --split all
```

Each set contains `program`, `seed` (same model, seed 2028), `ordinary` (ordinary query decomposition), and `whole` (whole-query probes). All other runs use seed 2027. Each scorer is trained for eight epochs. Configurations are in [`configs/`](configs/); the shared training defaults are in [`src/s2/train.py`](src/s2/train.py). Training saves `runs/<member>/ckpt/epoch_08.pt` and a `TRAINING_COMPLETE` marker. The eight configurations here are the final ensemble's development and full-training members; no earlier experimental queues are included.

A completed run is reused. An interrupted training run resumes from its saved epoch; exact stochastic replay after interruption is not guaranteed. Published inference-only checkpoints do not include optimizer state, so start retraining in a fresh `DITRAR_RUNS` directory.

## 4. Run the complete frozen system

### Use saved verifier readings (recommended for matching the published run)

Once the artifact bundle is available and preprocessing is complete:

```bash
.venv/bin/python scripts/reproduce.py --cohort official_val --reuse-readings
.venv/bin/python scripts/reproduce.py --cohort dev_confirm --reuse-readings
```

The script runs the four-member search, exports candidate queries/videos, applies the recorded verifier probabilities, and computes single-scorer, ensemble, verifier, and combined metrics. For a newly trained system, regenerate readings instead: its candidate videos may differ.

### Generate new LLM readings

```bash
export VLLM_USE_FLASHINFER_SAMPLER=0
export CUDA_HOME="$PWD/.venv-verifier/lib/python3.11/site-packages/nvidia/cu13"
.venv/bin/python scripts/reproduce.py \
  --cohort official_val \
  --verifier-python "$PWD/.venv-verifier/bin/python"
```

The verifier downloads the pinned `Qwen/Qwen3.5-27B` revision if it is not cached. It uses the original prompt, greedy decoding, structured yes/no answers, a 4,096-token context, prefix caching, and eight queries per transcript group. On validation, the reported run read the single scorer's top videos first and then the remaining ensemble videos; the script preserves this two-stage grouping because other queries share each prompt. Development readings use the union in one pass. Answers can still vary with runtime/hardware. For a fresh verifier rerun, use a new work/cache location or move the earlier reading outputs aside; completed readings are cached.

The verifier changes rankings only. It neither edits timestamps nor adds candidates. Its frozen weight is 1.0, the logit clip is ±4, and it reads the union of the top ten distinct videos from the single scorer and ensemble. The energy unit is calculated from the original scorer's top intervals, without labels.

### Reproduce selection on Dev-Tune

This optional command **updates** the two selection files under `configs/`, using only `dev_select`:

```bash
.venv/bin/python scripts/reproduce.py \
  --cohort dev_select --tune \
  --verifier-python "$PWD/.venv-verifier/bin/python"
```

It compares three versus four ensemble members, then verifier weights `{0.25, 0.5, 1.0, 2.0}`. The committed published choices are four members and weight 1.0. Do not retune on Dev-Test or validation. When evaluating the released models, leave the committed choices unchanged.

## Outputs and checks

- `results/ensemble_<cohort>.json`: members, ensemble subsets, recall, and paired intervals.
- `results/selector_<cohort>.json`: the four main systems, query-type metrics, and paired intervals.
- `work/ditrar_<cohort>.jsonl`: final ranked `(video, start, end, score)` predictions.
- `work/energy_unit_<cohort>.json`: label-free verifier score scale.
- `work/llm_<cohort>.json`: frozen-verifier probabilities and its unused suggested spans.

```bash
.venv/bin/python -m pytest -q
.venv/bin/python scripts/check_results.py --cohort official_val
```

For a CPU-only check of the published outputs, extract the artifact bundle and skip the GPU search:

```bash
.venv/bin/python scripts/reproduce.py --cohort official_val --reuse-readings --skip-search
```

The bootstrap uses 2,000 video-cluster resamples with seed 2027. It measures query-sampling uncertainty, not variability across training runs. Identical training configs produced differences of roughly 0.4 points in the research runs. Record hardware, package versions, and model revisions when reporting a reproduction.

## Code layout

```text
src/s2/                 witness-interval model, parser, training, exact search
src/ditrar/             final ensemble, transcript verifier, ranking and evaluation
scripts/                data preparation, training and reproduction entry points
configs/                eight final scorer configs and two frozen selection files
manifests/              fixed split IDs, input hashes and model/environment provenance
expected_results/       recorded final metrics and component comparisons
tests/                  parser, search, evaluation and release regression checks
docs/CHECKPOINTS.md      external artifact download/upload instructions
```

The packaging changes relocate paths, bundle the formerly external transcript reader, and compute the verifier's energy scale directly during search instead of depending on an earlier experiment's candidate pool. The scorer architecture, energy averaging, boundary refinement, NMS, transcript prompt, and ranking formulas are retained. See [`docs/RELEASE_VALIDATION.md`](docs/RELEASE_VALIDATION.md) for what was checked for this release and the limits of that validation.
