"""Fine-tune Whisper on Zeroth-Korean: full fine-tuning or LoRA, chosen by config.

    python src/train.py configs/small_lora.yaml

The best checkpoint is chosen on the validation split; the test set is never read here.
Running the same command again resumes from the last checkpoint. If the DEADLINE environment
variable (Unix time) passes, training saves a checkpoint and stops.
"""
import json
import os
import shutil
import sys
import time
from pathlib import Path

import jiwer
import torch
import yaml
from transformers import (Seq2SeqTrainer, Seq2SeqTrainingArguments, TrainerCallback,
                          WhisperForConditionalGeneration, WhisperProcessor, set_seed)
from transformers.trainer_utils import get_last_checkpoint

from data import DataCollatorSpeechSeq2Seq, SpeechDataset, load_zeroth
from normalize import normalize


class SessionCallback(TrainerCallback):
    """Stops at the deadline and adds up time and peak memory over resumed sessions."""

    def __init__(self, output_dir, resuming):
        self.file = Path(output_dir) / "progress.json"
        self.before = json.loads(self.file.read_text()) if resuming and self.file.exists() else {}
        self.deadline = float(os.environ.get("DEADLINE", "inf"))
        self.start = time.time()

    def usage(self):
        peak = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0
        return {"seconds": self.before.get("seconds", 0) + time.time() - self.start,
                "peak_vram_gb": max(self.before.get("peak_vram_gb", 0), peak)}

    def on_train_begin(self, args, state, control, **kwargs):
        self.start = time.time()

    def on_step_end(self, args, state, control, **kwargs):
        if time.time() > self.deadline and state.global_step < state.max_steps:
            control.should_save = control.should_training_stop = True

    def on_save(self, args, state, control, **kwargs):
        self.file.write_text(json.dumps(self.usage()))


def main(cfg_path):
    cfg = yaml.safe_load(open(cfg_path))
    out = Path(cfg["output_dir"])
    if (out / "train.json").exists():
        print(f"{out}: already trained")
        return
    set_seed(cfg.get("seed", 42))

    processor = WhisperProcessor.from_pretrained(cfg["model"], language="korean", task="transcribe")
    # float32 weights: mixed-precision training cannot unscale the gradients of float16 weights
    model = WhisperForConditionalGeneration.from_pretrained(cfg["model"], dtype=torch.float32)
    model.generation_config.language = "korean"
    model.generation_config.task = "transcribe"
    model.generation_config.forced_decoder_ids = None
    model.config.use_cache = False

    if cfg["method"] == "lora":
        from peft import LoraConfig, get_peft_model
        model.enable_input_require_grads()  # needed with gradient checkpointing
        model = get_peft_model(model, LoraConfig(
            r=cfg["lora_r"], lora_alpha=cfg["lora_alpha"], lora_dropout=cfg.get("lora_dropout", 0.05),
            target_modules=cfg.get("lora_targets", ["q_proj", "k_proj", "v_proj", "out_proj"]),
            bias="none"))
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"trainable parameters: {trainable:,} / {total:,}", flush=True)

    train = load_zeroth("train", cfg.get("max_train_samples"))
    val = load_zeroth("validation", cfg.get("max_eval_samples"))
    print(f"train: {len(train)} utterances, validation: {len(val)}", flush=True)

    def compute_metrics(pred):
        def decode(ids):
            ids = ids.copy()
            ids[ids == -100] = processor.tokenizer.pad_token_id
            return [normalize(x, "english") for x in processor.batch_decode(ids, skip_special_tokens=True)]
        return {"cer": jiwer.cer(decode(pred.label_ids), decode(pred.predictions))}

    cuda = torch.cuda.is_available()
    args = Seq2SeqTrainingArguments(
        output_dir=str(out),
        per_device_train_batch_size=cfg["batch_size"],
        per_device_eval_batch_size=cfg["batch_size"],
        gradient_accumulation_steps=cfg["grad_accum"],
        learning_rate=float(cfg["lr"]),
        warmup_steps=cfg.get("warmup_steps", 500),
        max_steps=cfg["max_steps"],
        gradient_checkpointing=cfg.get("gradient_checkpointing", True),
        gradient_checkpointing_kwargs={"use_reentrant": False},
        fp16=cuda and cfg.get("fp16", True), bf16=cuda and cfg.get("bf16", False),
        eval_strategy="steps", eval_steps=cfg["eval_steps"],
        save_strategy="steps", save_steps=cfg["eval_steps"], save_total_limit=2,
        logging_steps=cfg.get("logging_steps", 25), report_to=cfg.get("report_to", "none"),
        disable_tqdm=True,
        predict_with_generate=True, generation_max_length=225,
        load_best_model_at_end=True, metric_for_best_model="cer", greater_is_better=False,
        remove_unused_columns=False, label_names=["labels"],
        dataloader_num_workers=cfg.get("num_workers", 2),
        seed=cfg.get("seed", 42),
    )
    checkpoint = get_last_checkpoint(str(out)) if out.is_dir() else None
    if checkpoint:
        print(f"resuming from {checkpoint}", flush=True)
    session = SessionCallback(out, resuming=checkpoint is not None)
    trainer = Seq2SeqTrainer(
        model=model, args=args,
        train_dataset=SpeechDataset(train, processor), eval_dataset=SpeechDataset(val, processor),
        data_collator=DataCollatorSpeechSeq2Seq(processor, model.config.decoder_start_token_id),
        compute_metrics=compute_metrics, callbacks=[session],
    )
    trainer.train(resume_from_checkpoint=checkpoint)
    state, usage = trainer.state, session.usage()
    if state.global_step < cfg["max_steps"]:
        print(f"stopped at step {state.global_step}/{cfg['max_steps']}; run again to resume", flush=True)
        return

    trainer.save_model(str(out))
    processor.save_pretrained(str(out))
    with open(out / "train.json", "w") as f:
        json.dump({
            "config": cfg, "trainable_params": trainable, "total_params": total,
            "peak_vram_gb": round(usage["peak_vram_gb"], 2), "train_hours": round(usage["seconds"] / 3600, 3),
            "gpu": torch.cuda.get_device_name() if cuda else "cpu",
            "best_checkpoint": Path(state.best_model_checkpoint).name,
            "best_validation_cer": state.best_metric,
            "log": state.log_history,
        }, f, indent=2)
    for path in out.glob("checkpoint-*"):  # the best weights are saved above
        shutil.rmtree(path)


if __name__ == "__main__":
    main(sys.argv[1])
