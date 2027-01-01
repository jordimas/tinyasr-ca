"""Export the transfer initialization directly, with zero optimizer steps."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import torch
from safetensors.torch import load_file

run = Path(sys.argv[1]).resolve()
recipe = json.loads((run / "recipe.json").read_text())
state = json.loads((run / "training_status.json").read_text())
cfg = {k.replace("-", "_"): v for k, v in recipe["args"].items()}
cfg["blank_id"] = 0
cfg["model"] = load_file(run / "initial.safetensors")
# TinyASR serializes tensors in iteration order. SafeTensors can reorder them.
if (run / "tensor_order.json").is_file():
    order = json.loads((run / "tensor_order.json").read_text())
    if set(order) != set(cfg["model"]):
        raise ValueError("Incorrect tensor order list")
    cfg["model"] = {k: cfg["model"][k] for k in order}
env = os.environ | recipe["env"] | dict(V5_LANGS="ca", V5_TOK_SIZE=str(recipe["tokenizer_size"]))
exporter = Path(state["upstream"]) / "train/support/export_tzf2.py"
with tempfile.TemporaryDirectory() as tmp:
    weights = Path(tmp) / "initial.pt"
    torch.save(cfg, weights)
    subprocess.run([sys.executable, exporter, weights, run / "tokenizer", run / "initial.tzf",
                    "all=4g64,join=8,dec=8,embed=8", str(state["chunk"])], env=env, check=True)
