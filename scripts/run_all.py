"""Run baselines, training and evaluation, one job per GPU at a time.

    python scripts/run_all.py --smoke       # short check of every step
    python scripts/run_all.py --hours 11    # full run; stops training in time to evaluate and save

Finished jobs are skipped, so running it again continues where the last session stopped.
"""
import argparse
import collections
import json
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parent.parent
RESERVE_HOURS = 0.75  # kept after training for test evaluation and saving
BASELINES = {"small_zeroshot": "openai/whisper-small", "turbo_zeroshot": "openai/whisper-large-v3-turbo"}

ERRORS = []  # last lines of every failed job, repeated at the end of the log


def run(name, args, gpu=None, deadline=None):
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "TOKENIZERS_PARALLELISM": "false"}
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    if deadline:
        env["DEADLINE"] = str(deadline)
    process = subprocess.Popen([sys.executable, *map(str, args)], cwd=ROOT, env=env, text=True,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    tail = collections.deque(maxlen=25)
    for line in process.stdout:
        tail.append(line)
        print(f"[{name}] {line}", end="", flush=True)
    if code := process.wait():
        ERRORS.append(f"--- {name} (exit code {code}) ---\n{''.join(tail)}")
    return code


def run_parallel(jobs):
    """jobs: {name: function(gpu) -> exit code}. Returns the names of the failed jobs."""
    waiting, failed = queue.Queue(), []
    for job in jobs.items():
        waiting.put(job)

    def worker(gpu):
        while True:
            try:
                name, job = waiting.get_nowait()
            except queue.Empty:
                return
            if job(gpu) != 0:
                failed.append(name)

    gpus = list(range(torch.cuda.device_count())) or [None]
    threads = [threading.Thread(target=worker, args=(gpu,)) for gpu in gpus]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return failed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=["small_full", "small_lora", "small_lora_lr3e-4"], help="names in configs/")
    ap.add_argument("--hours", type=float, default=None, help="length of the session")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    start = time.time()
    deadline = start + (args.hours - RESERVE_HOURS) * 3600 if args.hours else None

    if run("data", ["src/data.py", "results/split.json"]) != 0:
        sys.exit("could not prepare the data")

    extra = ["--split", "validation", "--max_samples", "32"] if args.smoke else []
    prefix = "_smoke_" if args.smoke else ""
    configs = {}
    for name in args.runs:
        cfg = yaml.safe_load((ROOT / f"configs/{name}.yaml").read_text())
        path = ROOT / f"configs/{name}.yaml"
        if args.smoke:
            cfg.update(output_dir=f"outputs/_smoke_{name}", max_steps=20, eval_steps=10, warmup_steps=5,
                       logging_steps=5, max_train_samples=400, max_eval_samples=16)
            path = ROOT / f"outputs/_smoke_{name}.yaml"
            path.parent.mkdir(exist_ok=True)
            path.write_text(yaml.safe_dump(cfg))
            shutil.rmtree(ROOT / cfg["output_dir"], ignore_errors=True)
        configs[name] = (cfg, path)

    def evaluate(name, model, base, gpu):
        out = f"results/{prefix}{name}"
        if (ROOT / out / "metrics.csv").exists() and not args.smoke:
            print(f"[{name}] already evaluated")
            return 0
        command = ["src/evaluate.py", "--model", model, "--out", out, "--batch_size", "8", *extra]
        return run(name, command + (["--base", base] if base else []), gpu)

    def fine_tune(name, gpu):
        cfg, path = configs[name]
        if code := run(name, ["src/train.py", path], gpu, deadline):
            return code
        report = ROOT / cfg["output_dir"] / "train.json"
        if not report.exists():
            return 0  # stopped at the deadline
        target = ROOT / f"results/{prefix}{name}"
        target.mkdir(parents=True, exist_ok=True)
        shutil.copy(report, target)
        return evaluate(name, cfg["output_dir"], cfg["model"] if cfg["method"] == "lora" else None, gpu)

    failed = run_parallel({n: lambda gpu, n=n, m=m: evaluate(n, m, None, gpu) for n, m in BASELINES.items()})
    failed += run_parallel({n: lambda gpu, n=n: fine_tune(n, gpu) for n in configs})

    if args.smoke:
        for name, (cfg, _) in configs.items():
            report = ROOT / f"results/_smoke_{name}/train.json"
            if report.exists():
                t = json.loads(report.read_text())
                print(f"{name}: peak VRAM {t['peak_vram_gb']} GB on {t['gpu']}")
    else:
        run("summary", ["src/summarize.py", "results"])
    unfinished = [n for n, (cfg, _) in configs.items()
                  if n not in failed and not (ROOT / cfg["output_dir"] / "train.json").exists()]
    if unfinished:
        print(f"NOT FINISHED: {', '.join(unfinished)}. Run again to resume.")
    if failed:
        print("\n".join(ERRORS), flush=True)
        sys.exit(f"FAILED: {', '.join(failed)}")
    if args.smoke:
        for cfg, _ in configs.values():
            shutil.rmtree(ROOT / cfg["output_dir"], ignore_errors=True)
    if args.smoke or not unfinished:
        print("SMOKE TEST PASSED" if args.smoke else "ALL DONE")


if __name__ == "__main__":
    main()
