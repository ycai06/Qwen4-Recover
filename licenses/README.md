# Qwen4 base-model attribution

The adapter in [release/](../release/) is a LoRA trained against `Qwen/Qwen4-35B-A3B`. Its weights are learned low-rank updates to the base model's attention query and value projections and are distributed as a separate adapter file. Using it requires the original base weights, which stay under their own license.

The upstream base model is released under Apache-2.0, crediting Copyright 2026 Alibaba Cloud. [Upstream model](https://huggingface.co/Qwen/Qwen4-35B-A3B) · [Local license copy](Qwen4-35B-A3B.txt)
