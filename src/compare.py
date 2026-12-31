"""Paired bootstrap over utterances for the CER difference between two runs.

    python src/compare.py results/small_zeroshot results/small_lora_lr3e-4 --step nospace
"""
import argparse

import jiwer
import numpy as np
import pandas as pd

from normalize import STEPS, normalize


def errors(run, step):
    df = pd.read_csv(f"{run}/transcripts.csv", keep_default_na=False).sort_values("id")
    refs = [normalize(t, step) for t in df["ref"]]
    outs = [jiwer.process_characters(r, normalize(h, step)) for r, h in zip(refs, df["hyp"])]
    return (df["id"].tolist(), np.array([o.substitutions + o.deletions + o.insertions for o in outs]),
            np.array([len(r) for r in refs]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--step", default="english", choices=STEPS)
    ap.add_argument("--samples", type=int, default=5000)
    args = ap.parse_args()
    ids, ea, n = errors(args.a, args.step)
    other, eb, _ = errors(args.b, args.step)
    if ids != other:
        raise SystemExit("the two runs do not cover the same utterances")
    pick = np.random.default_rng(0).integers(0, len(n), (args.samples, len(n)))
    diff = 100 * (ea[pick].sum(1) - eb[pick].sum(1)) / n[pick].sum(1)
    low, high = np.percentile(diff, [2.5, 97.5])
    print(f"CER {args.a}: {100 * ea.sum() / n.sum():.2f}, {args.b}: {100 * eb.sum() / n.sum():.2f}, "
          f"difference {100 * (ea - eb).sum() / n.sum():.2f} points, 95% interval [{low:.2f}, {high:.2f}]")


if __name__ == "__main__":
    main()
