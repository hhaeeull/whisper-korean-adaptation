"""A random, tiny Whisper and a tiny fake Zeroth-Korean, so tests need no download."""
import io
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from datasets import Dataset, Features, Value
from tokenizers.pre_tokenizers import ByteLevel
from transformers import (WhisperConfig, WhisperFeatureExtractor, WhisperForConditionalGeneration,
                          WhisperProcessor, WhisperTokenizer)
from transformers.models.whisper.tokenization_whisper import LANGUAGES

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

# Whisper derives language ids from this order, so it must match the real vocabulary.
LANGUAGE_TOKENS = [f"<|{code}|>" for code in LANGUAGES]
SPECIAL = ["<|startoftranscript|>", *LANGUAGE_TOKENS, "<|translate|>", "<|transcribe|>",
           "<|startoflm|>", "<|startofprev|>", "<|nospeech|>", "<|notimestamps|>"]


@pytest.fixture(scope="session")
def tiny_whisper(tmp_path_factory):
    path = tmp_path_factory.mktemp("tiny-whisper")
    vocab = {c: i for i, c in enumerate(sorted(ByteLevel.alphabet()))}
    vocab["<|endoftext|>"] = len(vocab)
    tokenizer = WhisperTokenizer(vocab=vocab, merges=[], pad_token="<|endoftext|>",
                                 additional_special_tokens=SPECIAL)
    ids = {t: tokenizer.convert_tokens_to_ids(t) for t in [*SPECIAL, "<|endoftext|>"]}
    end = ids["<|endoftext|>"]
    model = WhisperForConditionalGeneration(WhisperConfig(
        vocab_size=len(tokenizer), d_model=32, encoder_layers=1, decoder_layers=1,
        encoder_attention_heads=2, decoder_attention_heads=2, encoder_ffn_dim=64, decoder_ffn_dim=64,
        decoder_start_token_id=ids["<|startoftranscript|>"], bos_token_id=end, eos_token_id=end,
        pad_token_id=end, suppress_tokens=None, begin_suppress_tokens=None))
    generation = model.generation_config
    generation._from_model_config = False  # as in the published checkpoints
    generation.is_multilingual = True
    generation.lang_to_id = {token: ids[token] for token in LANGUAGE_TOKENS}
    generation.task_to_id = {"transcribe": ids["<|transcribe|>"], "translate": ids["<|translate|>"]}
    generation.no_timestamps_token_id = ids["<|notimestamps|>"]
    generation.decoder_start_token_id = ids["<|startoftranscript|>"]
    generation.max_length = 448
    model.save_pretrained(path)
    WhisperProcessor(WhisperFeatureExtractor(feature_size=80), tokenizer).save_pretrained(path)
    return str(path)


@pytest.fixture(scope="session")
def tiny_zeroth(tmp_path_factory):
    root = tmp_path_factory.mktemp("zeroth")
    (root / "data").mkdir()
    rng = np.random.default_rng(0)

    def write(split, speakers, sentences):
        rows = []
        for speaker in speakers:
            for text in sentences:
                buffer = io.BytesIO()
                sf.write(buffer, rng.normal(0, 0.05, 8_000).astype("float32"), 16_000, format="FLAC")
                rows.append({"id": f"{speaker}_{len(rows)}", "speaker_id": speaker, "text": text,
                             "audio": {"bytes": buffer.getvalue(), "path": None}})
        features = Features({"id": Value("string"), "speaker_id": Value("int64"), "text": Value("string"),
                             "audio": {"bytes": Value("binary"), "path": Value("string")}})
        Dataset.from_list(rows, features=features).to_parquet(root / "data" / f"{split}-00000.parquet")

    write("train", range(100, 114), [f"문장 {i}번입니다." for i in range(10)])
    write("test", range(200, 202), ["문장 0번입니다.", "문장 1번입니다. ", "시험 문장."])
    return str(root)
