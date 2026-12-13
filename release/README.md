---
base_model: Qwen/Qwen4-35B-A3B
library_name: peft
tags:
- lora
- agent-evaluation
---

# Qwen4 Recover • experimental adapter

Predicts JSON next actions for a simulated workflow with changes of destination, explicit overrides and ambiguous requests. Requires the original Qwen4-35B-A3B weights. Use the project's src/verify.py PEFT injection workflow. Standard automatic adapter loading has not been tested.

One epoch on 480 generated examples, rank 8, alpha 16, attention query and value projections. Exact parsed JSON improved from 58/80 to 80/80 on 16 synthetic scenarios with five related branches each. Real-world agent performance is unknown. Never execute outputs without validation.
