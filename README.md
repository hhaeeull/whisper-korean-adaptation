# whisper-korean-adaptation

**English** | [한국어](README.ko.md)

Adapting OpenAI Whisper to Korean read speech (Zeroth-Korean): zero-shot, full fine-tuning and LoRA,
with the character error rate (CER) measured at each text normalization step.

**Main finding:** 422 of the 423 test sentences of Zeroth-Korean also occur in its training set, read by other
speakers. Fully fine-tuned with those sentences in the training data, Whisper small seems to reach a CER of 4.3%.
With them removed, the same configuration gets 9.4%, and Whisper large-v3-turbo without any training (5.4%) is
better than every fine-tuned small model.

This extends my French clinical ASR work (ICNLSP 2025, ICNLSP 2026: full fine-tuning vs LoRA,
large-v3 WER 26.9% → 13.7%) to Korean, where CER and spacing conventions change the picture.

## Results
CER (%) on the Zeroth-Korean test set (457 utterances, 10 speakers), by cumulative normalization step.
No speaker and no sentence is shared with the training or validation data.

| run | raw | punct | numbers | english | nospace |
|---|---|---|---|---|---|
| small zero-shot | 13.17 | 11.32 | 9.76 | 9.76 | 8.09 |
| **turbo zero-shot** | **7.27** | **6.17** | **5.43** | **5.43** | **3.43** |
| small full FT | 9.38 | 9.36 | 9.36 | 9.36 | 8.79 |
| small LoRA (lr 1e-3) | 9.56 | 9.55 | 9.55 | 9.55 | 9.23 |
| small LoRA (lr 3e-4) | 7.56 | 7.55 | 7.55 | 7.55 | 7.09 |

| run | trainable params | peak VRAM | train time | best step | validation CER |
|---|---|---|---|---|---|
| small full FT | 241.7 M | 5.0 GB | 2.8 h | 4000 | 7.58 |
| small LoRA (lr 1e-3) | 7.1 M | 2.1 GB | 3.4 h | 500 | 9.67 |
| small LoRA (lr 3e-4) | 7.1 M | 2.1 GB | 3.2 h | 4000 | 7.88 |

One Tesla T4 per run, 4,000 steps, time includes validation.

### 1. Test sentences in the training data
| run | original sentences in training | test sentences removed | difference |
|---|---|---|---|
| small full FT | 4.28 | 9.36 | +5.1 |
| small full FT, without one looping utterance (see below) | 2.46 | 7.12 | +4.7 |
| small LoRA (lr 1e-3) | 2.90 | 9.55 | not comparable |

CER (%) at the `english` step, same test set and same settings. The first run already had a speaker-disjoint
split, which was not enough. Removing the sentences also makes the training set 13% smaller
(18,193 → 15,832 utterances), so part of the difference may come from having less data.
The LoRA rows cannot be compared: that training diverged in the second run (see below).
Results of the first run are in `results/first_run`.

### 2. How much fine-tuning really helps
LoRA with lr 3e-4 lowers the CER of Whisper small from 9.76 to 7.55 (difference 2.2 points, 95% interval 1.5 to 2.9).
Without spaces the gain is only 1.0 point (0.2 to 1.8). About half of the gain is therefore learning the
spacing of the corpus, not recognizing the speech better.

### 3. Normalization
Zeroth-Korean spells numbers out and has no punctuation. For zero-shot turbo, normalization alone lowers the CER
from 7.27 to 3.43 without changing the model. Comparing raw CER would overstate the benefit of fine-tuning.

## Error analysis
- **Repetition loop.** In one utterance (`118_003_1332`) the fully fine-tuned model repeats 총부모 until the length
  limit. This single utterance causes 24% of its errors; without it the CER is 7.12 instead of 9.36.
  Full fine-tuning and LoRA (lr 3e-4) are therefore not clearly different here.
- **Unstable LoRA training.** With lr 1e-3 the training loss jumped to 19 around step 700 and validation CER stayed
  above 80%, so the best checkpoint is the one from step 500. In the first run the loss jumped too, but recovered.
  I added lr 3e-4 for this reason, after seeing the first run.
- **Number format.** Turbo writes "47주를" where the reference has "마흔 일곱 주를". The rule-based step reads
  numbers as Sino-Korean, so native Korean numbers still count as errors.
- **Unseen words.** Names and rare words are often wrong once the sentence is new: 하종강 → 하중강,
  늦깎이로 → 늪가기로, 피부암 → 피부함.
- **Possible extra speech in the audio.** For `105_003_0478` both zero-shot models transcribe a different sentence
  ("또 말씀하셔가지고 ... 녹음되고 있는거에요"), which suggests that someone else speaks in the recording. I have not
  listened to it.

## Data split
Zeroth-Korean has only a training and a test set, and many speakers read the same sentences. `src/data.py`:
1. removes every test sentence from the training set;
2. holds out 10 speakers and 10% of the remaining sentences for validation, with no speaker and no sentence
   shared with training. Utterances that match only one of the two are dropped.

| split | utterances | speakers | sentences |
|---|---|---|---|
| train | 15,832 | 95 | 2,322 |
| validation | 334 | 10 | 258 |
| test (unchanged) | 457 | 10 | 423 |

The best checkpoint is chosen on validation. The test set is only used for evaluation.

## Reproduce
```bash
pip install -r requirements.txt
python scripts/run_all.py --smoke      # short check of every step
python scripts/run_all.py --hours 11   # small and turbo zero-shot, small full FT and two LoRA runs
python -m pytest tests                 # no download, random tiny model
```
With two GPUs, two jobs run at the same time. Training stops before the session ends; run the same command
again to resume. `kaggle_run.ipynb` does this on Kaggle's free T4 x2.
For large-v3-turbo fine-tuning on a larger GPU (not run yet): `python scripts/run_all.py --runs turbo_full turbo_lora`.
Intervals: `python src/compare.py results/small_zeroshot results/small_lora_lr3e-4 --step nospace`.

Each run writes `results/<run>/metrics.csv` (CER/WER per normalization step), `transcripts.csv` and,
for fine-tuned models, `train.json` (parameters, peak VRAM, time, validation CER).

## Normalization steps (`src/normalize.py`)
| step | what it does |
|---|---|
| raw | NFC only |
| punct | remove punctuation, collapse whitespace |
| numbers | Arabic numerals → Sino-Korean reading (rule-based) |
| english | lowercase Latin script |
| nospace | remove spaces (spacing-insensitive CER) |

## Limitations
- Zeroth-Korean is read speech from news-like text; results do not transfer directly to spontaneous or clinical speech.
- Number normalization reads all numbers as Sino-Korean (no native-Korean counters like 한 개).
- Single seed per run. The intervals come from resampling test utterances; they cover neither training randomness
  nor the small number of test speakers (10).
- lr 3e-4 was added after the first test results were known, so the comparison between LoRA settings is exploratory.
- Whisper's own training data is not public, so I cannot rule out that it contains Zeroth-Korean.

## Data license
[Zeroth-Korean](https://www.openslr.org/40) is distributed under CC BY 4.0.
