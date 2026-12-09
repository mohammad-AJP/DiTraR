# Checkpoints and matching artifacts

**Download status: not uploaded yet.** The repository owner will replace this notice with the external archive URL and SHA-256 checksum. The README links here so it does not advertise an invented download URL. From-scratch training is available before the upload.

## What to upload

Use the maintainer utility to produce `ditrar-artifacts.tar` and its companion `.sha256` file, then upload both to your external storage:

```bash
.venv/bin/python scripts/package_artifacts.py \
  --source /path/to/VCMR-Semantic-Search-2027 \
  --output /path/outside/git/ditrar-artifacts.tar
```

The source is the original research workspace. Researchers do not need that workspace. The utility maps original run names using `manifests/run_names.json`, exports inference weights without optimizer state, and leaves the originals intact. It does not upload or add anything to Git.

The archive includes:

- Eight epoch-8 checkpoints: `dev_{program,seed,ordinary,whole}` and `val_{program,seed,ordinary,whole}`, with completion markers.
- Their fitted PCA basis, corpus subtitle embeddings, masks, speaker IDs/embeddings and vocabulary, name lexicon, and typed/ordinary query programs.
- Saved verifier probabilities for the three evaluation cohorts, including the validation baseline-first reading pass.
- Published single-scorer/ensemble predictions and energy scales for CPU-only metric checks.
- An artifact manifest with per-file SHA-256 values.

Use `--validation-only` for an archive with just the four full-training models and validation outputs. That archive cannot reproduce development results without retraining.

Do not bundle pretrained Qwen/CLIP/BGE weights, raw videos, feature archives, Python environments, or unrelated experiments. Those inputs are acquired separately using the README. Preprocessing artifacts derive from TVR; preserve its attribution and applicable distribution terms with the download.

## How to use the upload

After the download link is added above, download both files into `artifacts/` (ignored by Git). From the repository root:

```bash
(cd artifacts && sha256sum -c ditrar-artifacts.tar.sha256)
tar -xf artifacts/ditrar-artifacts.tar
.venv/bin/python scripts/verify_artifacts.py
```

Extraction populates `runs/`, `cache/`, `work/`, and `artifact_manifest.json`. Use default paths when extracting; if relocating with environment variables, move those directories consistently. Obtain the original TVR inputs, then run `scripts/prepare.py` and the reproduction commands in the README. Preserve the uploaded PCA and query programs when evaluating published weights.
