# Object-completeness-guided pixel ownership for scientific-figure extraction

Scientific AI needs machine-readable data that remain locked in published figures. This project uses large models in an iterative loop to decompose complex figures into scientific objects, reduce extraction failures, and improve numerical accuracy.

The central object is not an isolated detected curve. It is a set of reusable scientific objects with explicit pixel ownership, structural constraints, revision records, and point-level provenance.

## How it works

1. **Decompose the figure.** A primitive tree represents curves, markers, axes, legends, labels, and other objects on one shared canvas.
2. **Propose a revision.** Computer vision proposes pixel additions, removals, and transfers, then measures their before–after consequences.
3. **Use scientific context.** A language model supplies object counts, topology, layer order, and domain constraints. A vision-language model reviews local continuity in candidate tiles.
4. **Iterate.** Candidates are accepted, revised, or rejected. Accepted operations update the primitive tree and initiate the next round; failed post-review operations restore the previous state.
5. **Export with provenance.** Extracted values are labelled as measured, reconstructed, or unresolved and remain linked to their supporting object and calibration.

The framework improves through iteration rather than relying on one-pass recognition. New foundation models, detectors, segmenters, and CV algorithms can enter through the same interfaces, so the extraction system can advance together with the tools available to it.

## Repository contents

- `validation_v22/e0/`: object-completeness candidate revision, pixel conservation, occlusion priority, rollback, and state hashes.
- `validation_v22/backends/`: one OpenAI-compatible client for local or hosted text and vision models.
- `validation_v22/scripts/`: synthetic-data generation, controlled experiments, joint iteration, and Figure 7 redraw.
- `validation_v22/evidence/`: frozen per-case, per-round, and per-tile evidence used by the paper.
- `reproduction_v21/evidence/`: published-figure intervention, colour-consistency, and calibration evidence.
- `figures/`: final Figures 1–7 in PDF, PNG, SVG, and TIFF formats, with available source data and portable drawing scripts.
- `paper/`: the single-author manuscript in DOCX and PDF formats.

## Quick start

Python 3.11 or newer is recommended. No model download is required for unit tests or numerical recalculation.

```bash
python -m pip install -r requirements.txt
python -m unittest validation_v22.tests.test_e0_unit -v
python -m unittest validation_v22.tests.test_scoring validation_v22.tests.test_backends -v
python scripts/verify_release.py
```

The verification command recomputes the manuscript's numerical results from the frozen per-case tables and compares the complete JSON result with the stored reference.

To redraw Figure 7:

```bash
python validation_v22/scripts/make_figure7_v22.py
```

Outputs are written to `results/figures/Fig07/`; released figures are not overwritten.

## Use local or hosted models

Copy an example configuration to `models.local.json`, then set the endpoints and model names:

```bash
cp validation_v22/configs/models.example.json models.local.json
```

```json
{
  "llm": {
    "base_url": "http://127.0.0.1:8083/v1",
    "model": "qwen2.5-7b-instruct",
    "api_key_env": "LLM_API_KEY"
  },
  "vlm": {
    "base_url": "https://your-vision-provider.example/v1",
    "model": "your-vision-model",
    "api_key_env": "VLM_API_KEY"
  }
}
```

Local llama.cpp services and hosted OpenAI-compatible APIs use the same client. Text and vision models can be replaced independently. API keys come from environment variables; `models.local.json` is ignored by Git.

Run the joint-iteration experiment:

```bash
python validation_v22/scripts/closed_loop_c4.py --model-config models.local.json
```

The original experiments used Qwen2.5-7B-Instruct for text and Qwen2.5-VL-7B-Instruct for localized visual review. Model weights, inference servers, and CV binary libraries are not bundled.

## Synthetic data

The frozen synth3 dataset is distributed as `synth3_final.zip` through the GitHub `v0.1.0` Release. A separate Zenodo dataset record is planned. Extract the ZIP in the repository root so that its paths begin with:

```text
data/figs/synth3/
```

The repository already contains the derived per-case and per-dose evidence, so recalculation and Figure 7 redraw do not require the large data attachment.

See [REPRODUCING.md](REPRODUCING.md) for experiment commands and evidence mapping.

## Citation

```text
Runzhang Xie. Object-completeness-guided pixel ownership for automated data
extraction from scientific figures. Zenodo preprint, 2026.
https://doi.org/10.5281/zenodo.25739223
```

**Preprint DOI:** [10.5281/zenodo.25739223](https://doi.org/10.5281/zenodo.25739223)

If you use this work, please cite the preprint and acknowledge Runzhang Xie as the creator. When using the software or synth3 dataset, cite the corresponding Zenodo record when available.

Machine-readable citation metadata are provided in `CITATION.cff`, `CITATION.bib`, and `.zenodo.json`. The software and dataset DOIs can be added after their Zenodo records are published.

## License

Code is released under the MIT License. The manuscript, original figure artwork, and synth3 synthetic dataset are released under CC BY 4.0. Third-party publication excerpts are identified in the manuscript and are not covered by these licences; see `THIRD_PARTY_NOTICES.md`.
