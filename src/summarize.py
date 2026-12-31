"""Collect results/*/metrics.csv and results/*/train.json into markdown tables (for README)."""
import glob
import json
import os
import sys

import pandas as pd

root = sys.argv[1] if len(sys.argv) > 1 else "results"


def runs(filename):
    for f in sorted(glob.glob(f"{root}/*/{filename}")):
        name = os.path.basename(os.path.dirname(f))
        if not name.startswith("_"):
            yield name, f


def table(rows):
    return pd.DataFrame(rows).to_markdown(index=False, disable_numparse=True) if rows else "(no results yet)"


cer = []
for name, f in runs("metrics.csv"):
    df = pd.read_csv(f).set_index("step")["CER"]
    cer.append({"run": name, **{k: f"{v * 100:.2f}" for k, v in df.items()}})
training = []
for name, f in runs("train.json"):
    t = json.load(open(f))
    training.append({"run": name, "trainable params": f"{t['trainable_params']:,}",
                     "peak VRAM (GB)": t["peak_vram_gb"], "train time (h)": f"{t['train_hours']:.1f}",
                     "GPU": t["gpu"], "best step": t["best_checkpoint"].split("-")[-1],
                     "validation CER (%)": f"{t['best_validation_cer'] * 100:.2f}"})
md = (f"CER (%) on the test set, by normalization step\n\n{table(cer)}\n\n"
      f"Training (time includes validation)\n\n{table(training)}\n")
print(md)
open(f"{root}/summary.md", "w").write(md)
