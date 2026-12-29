# Reproducing the results

## 1. Environment

The original experiment environment is recorded in `validation_v22/configs/original_experiment_environment.json`, including Python and package versions and the SHA256 hashes of the two original Qwen models.

Install the public Python dependencies:

```bash
python -m pip install -r requirements.txt
```

The model client uses the Python standard library. Model weights and an inference server are needed only when making new model calls.

## 2. Tests

From the repository root:

```bash
python -m unittest validation_v22.tests.test_e0_unit -v
python -m unittest validation_v22.tests.test_scoring validation_v22.tests.test_backends -v
```

The E0 tests exercise additions, removals, transfers, shared references, revision loops, occlusion order, contamination, ambiguity, rollback-related state rules, and logging. Backend tests use a local mock HTTP service; they do not contact an external provider.

## 3. Recompute every manuscript summary

```bash
python scripts/recompute_evidence.py
python scripts/verify_release.py
```

`verify_release.py` runs the recalculation and compares `results/recomputed/independent_recalculation.json` with `validation_v22/evidence/recalculation_reference.json`.

The input tables cover:

| Evidence | Frozen input | Main output |
|---|---|---|
| OCL-20 joint iteration | `closed_loop_c4/per_case_arm_metrics.csv` | CV, LLM, VLM arm comparisons |
| Full local review | `local_gap_full_arm/per_case_metrics.csv`, `per_round.csv` | accepted operations, resolved regions, rollback |
| Multi-round missing-ink revision | `e2_multidose_loop/per_case_final.csv`, `per_round.csv`, `per_tile.csv` | coverage, F1, revision and rejection counts |
| Localized continuity review | `two_scale/per_tile.csv`, `gap_only_candidate.csv` | tile and candidate accuracy |
| Noise localization | `E1_localization/e1_per_case_final.csv` | dose–response means |
| Missing-ink reconstruction | `E2_residual/e2_per_case_final.csv` | coverage, precision, F1, P95 |
| Branch identity | `E3_discrete/e3_per_case_final.csv` | identity F1 and branch error |
| Real-caption field extraction | `c2_text/per_item_scores.csv` | field accuracy and unknown-field handling |
| Published-figure development diagnostics | `v21_regression/` | paired corrections and zero-denominator F1 |

The complete per-round records for the full local review and multi-round missing-ink experiments are included as frozen evidence. Their new model-driven execution requires the earlier C5 candidate-generation component, which is not part of this public snapshot; the independent recalculation uses their final per-case, per-round, and per-tile records directly.

## 4. Redraw Figure 7

```bash
python validation_v22/scripts/make_figure7_v22.py
```

This reads the three frozen E1/E2/E3 dose tables, writes per-panel source CSVs, and produces PNG, PDF, SVG, and TIFF files under `results/figures/Fig07/`.

The deterministic Figure 4 and Figure 5 drawing scripts are also included:

```bash
python figures/Fig04/figure4_v20.py
python figures/Fig05/figure5_v23.py
```

They write to `results/figures/` and do not modify the released figure assets.

## 5. Rebuild or validate synth3

Download `synth3_final.zip` from the repository's Release and extract it in the repository root. Then run:

```bash
python validation_v22/scripts/validate_synth3.py --root . --partition final --repro none
python validation_v22/scripts/e1_localization.py --split final
python validation_v22/scripts/e2_residual_repair.py --split final
python validation_v22/scripts/e3_discrete_structure.py --split final
```

To generate a fresh dataset from the frozen configuration:

```bash
python validation_v22/scripts/build_synth3.py --root . --partition final
```

The analysis plan, seed pools, dose grids, styles, and cluster-bootstrap definition are stored in `validation_v22/configs/`.

## 6. Make new joint-iteration calls

Create `models.local.json` from `validation_v22/configs/models.example.json`. Each model section accepts:

- `base_url`: service root, `/v1` root, or full `/chat/completions` URL;
- `model`: provider-side model name;
- `api_key_env`: environment variable containing the API key;
- `timeout_s`: request timeout;
- `headers`: optional provider-specific HTTP headers.

Then run:

```bash
python validation_v22/scripts/closed_loop_c4.py \
  --model-config models.local.json \
  --arms CV_only,CV_LLM,CV_VLM,CV_LLM_VLM
```

The same script can run the CV-only arm without a model configuration:

```bash
python validation_v22/scripts/closed_loop_c4.py --arms CV_only
```
