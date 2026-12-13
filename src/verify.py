"""Rebuild original model, load saved LoRA from disk, repeat evaluation."""
from pathlib import Path

from train import model, torch, evaluate, get_peft_model_state_dict
from safetensors.torch import load_file
from peft import set_peft_model_state_dict
weights = Path("adapter/adapter_model.safetensors")
if not weights.is_file():
    weights = Path(__file__).resolve().parents[1] / "release" / weights.name
state = load_file(weights)
assert len(state)==40
result=set_peft_model_state_dict(model,state)
assert not result.unexpected_keys and not any('lora_' in k for k in result.missing_keys)
for k,v in get_peft_model_state_dict(model).items():
    assert torch.equal(state[k],v.cpu())
evaluate('reloaded')
