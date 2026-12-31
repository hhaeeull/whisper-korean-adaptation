import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest
import yaml

from data import split_train
from normalize import normalize

ROOT = Path(__file__).resolve().parent.parent


def test_split_shares_no_speaker_and_no_sentence():
    pairs = [(s, f"t{t}") for s in range(30) for t in range(50)]
    speakers, texts = zip(*pairs)
    train, val = split_train(speakers, texts)
    assert len(train) == 20 * 45 and len(val) == 10 * 5
    for column in (speakers, texts):
        assert not {column[i] for i in train} & {column[i] for i in val}
    assert (train, val) == split_train(speakers, texts)


def test_split_leaves_out_test_sentences():
    speakers, texts = zip(*[(s, f"문장 {t}") for s in range(30) for t in range(50)])
    before = split_train(speakers, texts)
    test_texts = {texts[before[0][0]], texts[before[1][0]] + " "}
    train, val = split_train(speakers, texts, test_texts)
    assert train and val
    assert not {t.strip() for t in test_texts} & {texts[i] for i in train + val}


@pytest.mark.parametrize("step, expected", [
    ("raw", "2026년, Whisper 10000번!"),
    ("punct", "2026년 Whisper 10000번"),
    ("numbers", "이천이십육년 Whisper 만번"),
    ("english", "이천이십육년 whisper 만번"),
    ("nospace", "이천이십육년whisper만번"),
])
def test_normalize(step, expected):
    assert normalize("2026년, Whisper 10000번!", step) == expected


@pytest.fixture
def project(tmp_path, tiny_whisper, tiny_zeroth, monkeypatch):
    for name in ("src", "scripts"):
        shutil.copytree(ROOT / name, tmp_path / name)
    (tmp_path / "configs").mkdir()
    for path in ROOT.glob("configs/small_*.yaml"):
        cfg = yaml.safe_load(path.read_text())
        cfg.update(model=tiny_whisper, max_steps=6, eval_steps=2, warmup_steps=1, batch_size=2,
                   grad_accum=1, num_workers=0, logging_steps=1)
        (tmp_path / "configs" / path.name).write_text(yaml.safe_dump(cfg))
    script = tmp_path / "scripts/run_all.py"
    script.write_text(script.read_text().replace("openai/whisper-small", tiny_whisper)
                      .replace("openai/whisper-large-v3-turbo", tiny_whisper))
    monkeypatch.setenv("ZEROTH_DATASET", tiny_zeroth)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    return tmp_path


def launch(project, *command, **env):
    done = subprocess.run([sys.executable, *command], cwd=project, env={**os.environ, **env},
                          capture_output=True, text=True)
    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-3000:]
    return done.stdout


def test_full_run_then_nothing_left(project):
    out = launch(project, "scripts/run_all.py")
    assert "ALL DONE" in out
    for run in ("small_zeroshot", "turbo_zeroshot", "small_full", "small_lora"):
        assert (project / f"results/{run}/metrics.csv").exists()
    split = json.loads((project / "results/split.json").read_text())
    for pair in ("train_validation", "train_test", "validation_test"):
        assert split[f"shared_{pair}"] == {"speakers": 0, "sentences": 0}
    lora = json.loads((project / "results/small_lora/train.json").read_text())
    assert 0 < lora["trainable_params"] < lora["total_params"]
    assert not list(project.glob("outputs/*/checkpoint-*"))
    assert "small_lora" in (project / "results/summary.md").read_text()
    again = launch(project, "scripts/run_all.py")
    assert "already trained" in again and "already evaluated" in again


@pytest.mark.parametrize("name", ["small_full", "small_lora"])
def test_stops_at_deadline_and_resumes(project, name):
    first = launch(project, "src/train.py", f"configs/{name}.yaml", DEADLINE=str(time.time() - 1))
    assert "stopped at step 1/6" in first
    assert not (project / f"outputs/{name}/train.json").exists()
    second = launch(project, "src/train.py", f"configs/{name}.yaml")
    assert "resuming from" in second and "checkpoint-1" in second
    assert (project / f"outputs/{name}/train.json").exists()


def test_smoke(project):
    assert "SMOKE TEST PASSED" in launch(project, "scripts/run_all.py", "--smoke")
