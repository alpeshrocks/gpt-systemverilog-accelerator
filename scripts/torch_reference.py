"""Write reference logits with the sibling's own PyTorch model.

Run it with the sibling's Python, which has PyTorch installed:

    PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=../gpt-from-scratch-toolcalling/src \\
        ../gpt-from-scratch-toolcalling/.venv/bin/python scripts/torch_reference.py

The model is random and very small, so the file stays small. It pins the float model of
this repository to the original: RMSNorm, rotary embedding, attention, GELU and tying.
"""

from pathlib import Path

import numpy as np
import torch
from scratchgpt.config import ModelConfig
from scratchgpt.model.gpt import GPT

torch.manual_seed(3)
torch.set_num_threads(2)
config = ModelConfig(vocab_size=24, block_size=20, n_layer=2, n_head=2, d_model=16)
model = GPT(config).double().eval()
with torch.no_grad():
    for parameter in model.parameters():
        parameter.mul_(4.0 if parameter.dim() == 2 else 1.1)
ids = torch.randint(0, 24, (3, 20))
with torch.no_grad():
    logits = model(ids)
weights = {f"w/{k}": v.numpy() for k, v in model.state_dict().items() if k != "lm_head.weight"}
shape = {"vocab": 24, "block": 20, "layers": 2, "heads": 2, "width": 16}
target = Path(__file__).resolve().parents[1] / "tests" / "data" / "torch_reference.npz"
np.savez_compressed(target, ids=ids.numpy(), logits=logits.numpy(), **weights, **shape)
