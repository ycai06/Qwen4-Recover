# Pilot 01 • December 12, 2026

Qwen/Qwen4-35B-A3B, RTX PRO 6000 Blackwell Server Edition, BF16 frozen model with n-gram embeddings on CPU. LoRA trained 1,024,000 parameters over 60 optimizer steps. No quantization. Greedy evaluation with thinking off and 56 new tokens maximum.

| Next action | Base | LoRA |
|---|---:|---:|
| User overrides suggested fallback | 5/16 | 16/16 |
| User changes destination | 7/16 | 16/16 |
| Follow fallback | 15/16 | 16/16 |
| Clarify | 16/16 | 16/16 |
| Preserve | 15/16 | 16/16 |
| Total | 58/80 | 80/80 |

The fresh reload and in-memory predictions had identical SHA-256 digest e31c45e60900733577643faf6da1af40ad2bccd8f9f8c496a7adf7b6f84a0e87. The scorer compares parsed JSON objects. Five branches share each of 16 initial scenarios. These results do not establish performance on unseen schemas, free-form tasks or actual tool execution. A stronger test should use human-authored multi-step corrections, competing constraints, new action types and a prompt-only baseline.

## Reproduction

Use runs/pilot-01/versions.txt as an environment record. The pod used the RunPod PyTorch 2.8.0 Python 3.11 CUDA 12.8.1 image. Use the tokenizer-compat subfolder. Cache the original model first. In runs/pilot-01 run python ../../src/verify.py to inject matching adapters, load the saved state, check tensors and evaluate. For fresh training use an empty run directory. Only the custom PEFT injection path was verified.
