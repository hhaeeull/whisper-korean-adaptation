"""Transcribe a split (the test set by default) and report CER/WER at each normalization step.

Usage:
  python src/evaluate.py --model openai/whisper-large-v3-turbo --out results/turbo_zeroshot
  python src/evaluate.py --model outputs/small_lora --base openai/whisper-small --out results/small_lora
"""
import argparse
import json
import os

import jiwer
import pandas as pd
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor

from data import SR, load_zeroth, read_audio
from normalize import STEPS, normalize


def load_model(path, base, dtype, device):
    if base:  # LoRA adapter dir
        from peft import PeftModel
        model = WhisperForConditionalGeneration.from_pretrained(base, dtype=dtype)
        model = PeftModel.from_pretrained(model, path).merge_and_unload()
        processor = WhisperProcessor.from_pretrained(base)
    else:
        model = WhisperForConditionalGeneration.from_pretrained(path, dtype=dtype)
        processor = WhisperProcessor.from_pretrained(path)
    return model.to(device).eval(), processor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--base", default=None, help="base model id when --model is a LoRA adapter")
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--split", default="test", choices=["validation", "test"])
    ap.add_argument("--max_samples", type=int, default=None)
    ap.add_argument("--num_beams", type=int, default=1)
    args = ap.parse_args()

    if torch.cuda.is_available():
        device, dtype = "cuda", torch.float16
    elif torch.backends.mps.is_available():  # Apple Silicon (M1/M2...): quick local checks only
        device, dtype = "mps", torch.float32
    else:
        device, dtype = "cpu", torch.float32
    model, processor = load_model(args.model, args.base, dtype, device)
    ds = load_zeroth(args.split, args.max_samples)

    hyps, refs, ids = [], [], []
    for i in range(0, len(ds), args.batch_size):
        b = ds[i : i + args.batch_size]
        feats = processor.feature_extractor(
            [read_audio(a) for a in b["audio"]], sampling_rate=SR, return_tensors="pt"
        ).input_features.to(device, dtype)
        with torch.no_grad():
            out = model.generate(feats, language="ko", task="transcribe", num_beams=args.num_beams)
        hyps += processor.batch_decode(out, skip_special_tokens=True)
        refs += b["text"]
        ids += b.get("id", list(range(i, i + len(b["text"]))))
    print(f"transcribed {len(ds)} utterances", flush=True)

    os.makedirs(args.out, exist_ok=True)
    rows = []
    for st in STEPS:
        r = [normalize(x, st) for x in refs]
        h = [normalize(x, st) for x in hyps]
        keep = [k for k, x in enumerate(r) if x]
        r, h = [r[k] for k in keep], [h[k] for k in keep]
        row = {"step": st, "CER": jiwer.cer(r, h)}
        if st != "nospace":
            row["WER"] = jiwer.wer(r, h)
        rows.append(row)
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    df.to_csv(f"{args.out}/metrics.csv", index=False)
    pd.DataFrame({"id": ids, "ref": refs, "hyp": hyps}).to_csv(f"{args.out}/transcripts.csv", index=False)
    with open(f"{args.out}/run.json", "w") as f:
        json.dump(vars(args), f, indent=2)


if __name__ == "__main__":
    main()
