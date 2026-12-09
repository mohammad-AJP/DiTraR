# Release validation

This release is a portable extraction of the final scorer/ensemble/verifier pipeline. Earlier experiment runners, candidate reranking rules, archived research histories, and bulk data are not included.

## Checks completed

- **74 tests passed; one GPU integration test skipped.** Tests cover the parser, interval/lattice arithmetic, NMS, retrieval metrics, bootstrap behavior, fixed split separation, and protection against ground-truth leakage. Release regression tests check final configurations, transcript rendering, candidate ordering, and that verification preserves candidate identities and boundaries.
- **Exact official-validation replay.** The packaged selector/evaluator was run on all 10,895 queries using the original single-scorer/ensemble predictions and verifier probabilities. Every recorded metric and paired-bootstrap result matched `expected_results/selector_official_val.json`, including the full system's 24.36 / 13.55 R@1 and 51.49 VR@1.
- **Energy-scale equivalence on all three cohorts.** Computing the standard deviation of the original retained interval scores in the top-ranked video reproduces the archived candidate-pool statistic, to floating-point precision: 1.1719443474166786 (Dev-Tune), 1.180569913423016 (Dev-Test), and 1.4563924919750377 (validation). This removes the dependency on the earlier experiment's candidate pool.
- **Original grouped prompt preserved.** The grouped verifier's HEAD, TAIL and numeric response pattern match the source reader exactly. Validation's baseline-first grouping is retained.
- Python compilation, CLI import, repository-relative documentation links, and wheel construction were checked. Installation instructions use an editable checkout because configs and split manifests live alongside the source.
- Package versions and pretrained-model revisions were recorded from the existing retrieval and verifier environments. Annotation/subtitle checksums were recorded from the inputs used by the research workspace.

## Limits of these checks

No usable NVIDIA GPU was available on the release-preparation host. Full feature regeneration, retraining, GPU search, and fresh Qwen inference were **not rerun** for this packaging task. The exact metric replay checks the final ranking/evaluation path with saved inputs; it does not establish that a fresh training run is bit-identical. A clean, network-based installation of both pinned environments was not performed. The test suite used the existing retrieval environment.

The pretrained encoder revisions are pinned to snapshots present in the research environment. The bundled query programs preserve the original parsing; rebuilding Stanza resources can produce differences. The checkpoint and preprocessing archive is not yet uploaded. The maintainer export command is provided, but the multi-gigabyte archive was not generated or uploaded during this release.

The frozen choices and original expected-result files are retained. `manifests/source_provenance.json` records the research commit and source-file hashes; `manifests/run_names.json` maps original run IDs to the release's eight readable member names.
