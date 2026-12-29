# Object-completeness-guided figure extraction

A Python library for iterative pixel ownership and object-completeness revision in scientific-figure extraction, chart and plot digitization, and curve-extraction workflows. It uses computer-vision proposals, structural constraints, and optional vision-language-model review to add, remove, or transfer pixels while preserving an auditable decision history.

The central object is not an isolated detected curve. It is a set of scientific objects with explicit pixel ownership, structural constraints, revision records, and provenance.

![LLM–VLM–CV iterative loop](docs/images/cv-llm-vlm-loop.jpg)

## What the library provides

- **Object and state model:** curves, masks, references, layer order, and structural constraints.
- **Counterfactual revision:** measure whether adding, removing, or transferring pixels improves an object without damaging others.
- **Iterative control:** accept, revise, reject, or leave candidates unresolved; accepted updates enter the next round.
- **Replaceable model backends:** one OpenAI-compatible interface for local or hosted text and vision models.
- **Auditable outputs:** final masks, decisions, reason codes, state hashes, and optional JSONL logs.

The package operates on existing object masks and candidate operations. A figure-specific detector, segmenter, or calibration adapter supplies the initial masks and proposals; the revision engine then evaluates and updates them.

## Install

Python 3.10 or newer is required.

```bash
git clone https://github.com/RunzhangXie/object-completeness-figure-extraction.git
cd object-completeness-figure-extraction
python -m pip install .
```

For development, use `python -m pip install -e .`.

## Run the minimal example

```bash
python examples/repair_gap.py
```

The example constructs a curve with a three-pixel gap, proposes the missing pixels, and evaluates the before/after state. It prints an accepted decision, coverage changing from `0.85` to `1.0`, and no remaining gap. No model service is needed.

## Use the revision engine

```python
from object_completeness import (
    ObjectConstraints,
    ObjectSpec,
    PixelOperation,
    RevisionConfig,
    RevisionContext,
    RevisionEngine,
)

context = RevisionContext(
    case_id="figure-001",
    shape=current_mask.shape,
    masks={"curve_a": current_mask},
    specs={
        "curve_a": ObjectSpec(
            "curve_a",
            kind="data_curve",
            references=("trajectory:curve_a",),
            constraints=ObjectConstraints(required_components=1),
        )
    },
    support_masks={"curve_a": observed_ink},
    observed_ink_mask=observed_ink,
    image=rgb_image,
)

proposal = PixelOperation.from_mask(
    candidate_mask,
    "add-gap-1",
    "add",
    "curve_a",
    granularity="gap_fragment",
    proposal_source="residual",
)
result = RevisionEngine(RevisionConfig(vlm_mode="off")).run(
    context,
    proposals=[proposal],
)
revised_mask = result.final_context.masks["curve_a"]
```

`PixelOperation` also supports `remove` and `transfer`. A custom proposer can be passed to `RevisionEngine.run()` for multiple revision rounds. See the docstrings in `src/object_completeness/` for all constraints and configuration options.

## Connect local or hosted models

Copy the example configuration and edit the endpoints and provider-side model names:

```bash
cp examples/models.example.json models.local.json
```

```python
from object_completeness import RevisionConfig, RevisionEngine, load_model_clients

clients = load_model_clients("models.local.json")
engine = RevisionEngine(
    RevisionConfig(vlm_mode="always"),
    vlm_client=clients["vlm"],
)
```

The JSON file accepts `llm` and `vlm` sections. Each section supports `base_url`, `model`, `api_key_env`, `timeout_s`, and optional `headers`. API keys are read from the named environment variables; `models.local.json` is ignored by Git.

The original research experiments used Qwen2.5-7B-Instruct and Qwen2.5-VL-7B-Instruct. Model weights and inference servers are not bundled. Other local or hosted OpenAI-compatible models can be configured through the same interface.

## Tests

```bash
python -m pip install -e .
python -m unittest discover -s tests -v
```

The tests exercise additions, removals, transfers, shared references, revision loops, occlusion order, contamination, ambiguity, rollback-related state rules, logging, metrics, and mock model endpoints. They do not contact an external provider.

## Repository layout

```text
src/object_completeness/   Algorithm, state, rules, and model backends
tests/                     Unit and interface tests
examples/                  Minimal revision example and model configuration
docs/images/               Project overview image
pyproject.toml             Package metadata and dependencies
```

The manuscript, final article figures, experimental drivers, and evidence tables are research artefacts rather than software dependencies. The preprint is available through the DOI below. The optional `synth3_final.zip` Release asset contains the synthetic validation dataset and is not required for installation or tests.

## Citation

```text
Runzhang Xie. Object-completeness-guided pixel ownership for automated data
extraction from scientific figures. Zenodo preprint, 2026.
https://doi.org/10.5281/zenodo.25739223
```

If you use this work, please cite the preprint and acknowledge Runzhang Xie as the creator. Machine-readable citation metadata are provided in `CITATION.cff` and `CITATION.bib`.

## Keywords

Scientific figure extraction, scientific data extraction, chart digitization, plot digitization, graph digitization, curve extraction, figure-to-data, computer vision, LLM, VLM, document AI, pixel ownership, object completeness, and research software.

## License

Code is released under the MIT License. The synth3 synthetic dataset is released under CC BY 4.0; see `LICENSE-DATA`. The accompanying manuscript and original figure artwork are distributed separately through Zenodo under CC BY 4.0. Third-party figure citations, copyright limits, and the Doubao image credit are recorded in `NOTICE.md`.
