"""Zeroth-Korean loading, train/validation split and Whisper feature preparation.

    python src/data.py results/split.json    # write split statistics
"""
import io
import json
import os
import random
import sys
from dataclasses import dataclass
from typing import Any

import soundfile as sf
import torch
from datasets import Audio, load_dataset

from normalize import normalize

DATASET_ID = os.environ.get("ZEROTH_DATASET", "kresnik/zeroth_korean")
SR = 16000
VAL_SPEAKERS = 10
VAL_SENTENCES = 0.1  # share of the distinct training sentences
SPLIT_SEED = 42      # fixed, so that every run is selected on the same validation set


def sentence_key(text):
    return normalize(text, "nospace")


def split_train(speakers, texts, test_texts=(), n_speakers=VAL_SPEAKERS, sentence_share=VAL_SENTENCES,
                seed=SPLIT_SEED):
    """Indices of a training and a validation set that share no speaker and no sentence.

    Sentences of the test set are removed from both: almost all of them (422 of 423) also occur in
    the original training set, read by other speakers.

    Zeroth-Korean has many speakers reading the same sentences. Holding out speakers alone would
    leave the validation sentences in the training set, so utterances that match only one of the
    two held-out groups are dropped from both sets.
    """
    rng = random.Random(seed)
    test_keys = {sentence_key(t) for t in test_texts}
    usable = {t for t in set(texts) if sentence_key(t) not in test_keys}
    val_speakers = set(rng.sample(sorted(set(speakers)), n_speakers))
    sentences = sorted({t for s, t in zip(speakers, texts) if s in val_speakers and t in usable})
    n_sentences = max(1, round(len(usable) * sentence_share))
    val_texts = set(rng.sample(sentences, min(n_sentences, len(sentences))))
    train, val = [], []
    for i, (speaker, text) in enumerate(zip(speakers, texts)):
        if text not in usable:
            continue
        if speaker in val_speakers and text in val_texts:
            val.append(i)
        elif speaker not in val_speakers and text not in val_texts:
            train.append(i)
    return train, val


def load_zeroth(split: str, max_samples: int | None = None):
    """split: "train", "validation" (both cut from the original training set) or "test"."""
    ds = load_dataset(DATASET_ID, split="test" if split == "test" else "train")
    ds = ds.cast_column("audio", Audio(decode=False))  # decoded with soundfile in read_audio
    if split != "test":
        test_texts = load_dataset(DATASET_ID, split="test")["text"][:]
        train, val = split_train(ds["speaker_id"][:], ds["text"][:], test_texts)
        ds = ds.select(train if split == "train" else val)
    if max_samples:
        ds = ds.select(range(min(max_samples, len(ds))))
    return ds


def read_audio(audio):
    wav, sr = sf.read(io.BytesIO(audio["bytes"]) if audio.get("bytes") else audio["path"], dtype="float32")
    if sr != SR:
        raise ValueError(f"expected {SR} Hz audio, got {sr}")
    return wav


class SpeechDataset(torch.utils.data.Dataset):
    """Computes features on the fly: storing them for the whole training set takes over 20 GB."""

    def __init__(self, ds, processor, max_label_len: int = 448):
        self.ds, self.processor, self.max_label_len = ds, processor, max_label_len

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        row = self.ds[int(i)]
        features = self.processor.feature_extractor(read_audio(row["audio"]), sampling_rate=SR)
        return {"input_features": features.input_features[0],
                "labels": self.processor.tokenizer(row["text"]).input_ids[: self.max_label_len]}


@dataclass
class DataCollatorSpeechSeq2Seq:
    processor: Any
    decoder_start_token_id: int

    def __call__(self, features):
        inputs = [{"input_features": f["input_features"]} for f in features]
        batch = self.processor.feature_extractor.pad(inputs, return_tensors="pt")
        lab = self.processor.tokenizer.pad([{"input_ids": f["labels"]} for f in features], return_tensors="pt")
        labels = lab["input_ids"].masked_fill(lab.attention_mask.ne(1), -100)
        if (labels[:, 0] == self.decoder_start_token_id).all().item():
            labels = labels[:, 1:]
        batch["labels"] = labels
        return batch


def split_statistics():
    original = load_dataset(DATASET_ID, split="train").select_columns(["speaker_id", "text"])
    parts = {name: load_zeroth(name) for name in ("train", "validation", "test")}
    speakers = {k: set(d["speaker_id"][:]) for k, d in parts.items()}
    texts = {k: {sentence_key(t) for t in d["text"][:]} for k, d in parts.items()}
    stats = {k: {"utterances": len(d), "speakers": len(speakers[k]), "sentences": len(texts[k])}
             for k, d in parts.items()}
    stats["dropped_from_original_train"] = len(original) - len(parts["train"]) - len(parts["validation"])
    for a, b in (("train", "validation"), ("train", "test"), ("validation", "test")):
        stats[f"shared_{a}_{b}"] = {"speakers": len(speakers[a] & speakers[b]),
                                    "sentences": len(texts[a] & texts[b])}
    return stats


if __name__ == "__main__":
    stats = split_statistics()
    os.makedirs(os.path.dirname(sys.argv[1]) or ".", exist_ok=True)
    with open(sys.argv[1], "w") as f:
        json.dump(stats, f, indent=2)
    print(json.dumps(stats, indent=2))
