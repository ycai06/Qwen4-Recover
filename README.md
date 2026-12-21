---
base_model: Qwen/Qwen4-35B-A3B
library_name: peft
tags:
- lora
- agent-evaluation
---

# Qwen4 Recover • pilot

A next-action adapter for a simulated two-turn workflow. Each prompt asks for one JSON action. The intended behavior is to apply a correction, preserve an unchanged plan, use a supplied fallback after a failure, prioritize a user override, or ask about an ambiguous destination. No tools are executed. Do not connect predictions directly to real actions.

In the pilot, exact JSON accuracy improved from **58/80 (72.5%)** with stock Qwen4 to **80/80 (100%)** with the adapter. Each of 16 synthetic scenarios has five related cases. See the [pilot report](docs/pilot-01.md) for the breakdown and limitations.

[Download the adapter weights](release/adapter_model.safetensors) · [Model card](release/README.md)

## Design

Run `python src/recover.py` to regenerate 480 training records and 80 evaluation records. The evaluation uses separate tasks, formats, destination vocabularies and sentence templates. Each of 16 evaluation scenarios branches into five related cases. Count scenarios, not individual branches, as independent examples. Responses include only the action and arguments. The first assistant action is supplied in context.

The pilot trains rank-8 adapters on query and value projections in full attention blocks. Only the final assistant answer and end token receive loss. Training uses batch size 8 with gradient checkpointing, AdamW, learning rate 0.0001 and one epoch. Run `python src/train.py` with the training environment and enough GPU and host memory. This downloads the original checkpoint and writes local artifacts. Keep separate output directories across runs. Score saved predictions with `python src/recover.py runs/pilot-01/base.json` or `python src/recover.py runs/pilot-01/tuned.json`.

## Scope

A single fixed schema, small vocabulary, synthetic templates and deterministic generation make this a pipeline test. These tests cannot establish general agent reliability or recovery on real tools. Testing on unseen schemas, less predictable names, and multi-step failures remains future work.

## Project map

| Location | Contents |
|---|---|
| src/ | Dataset generator, scorer and LoRA trainer |
| data/ | Fixed training and evaluation snapshots |
| tests/ | Run with `python -m unittest discover tests` |
| runs/pilot-01/ | Reproducibility record, predictions and environment |
| release/ | Model card, configuration and verified adapter weights |
| docs/ | Experiment notes |

For a new run, create a fresh directory under runs, enter it and use `python ../../src/train.py`. Keep credentials, raw logs and local SSH files out of releases.

## License

MIT for the code and adapter in this repository, see [LICENSE](LICENSE). The adapter is trained on `Qwen/Qwen4-35B-A3B` (Apache-2.0); see [licenses/](licenses/README.md) for the base-model notice.
