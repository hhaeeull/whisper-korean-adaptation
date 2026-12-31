"""Korean text normalization, applied step by step so CER can be reported per step.

Steps (cumulative):
  raw        : no change
  punct      : remove punctuation, collapse whitespace
  numbers    : Arabic numerals -> Sino-Korean reading (simple rule-based)
  english    : drop Latin-script tokens' case differences (lowercase)
  nospace    : remove all spaces (spacing-insensitive CER)
"""
import re
import unicodedata

STEPS = ["raw", "punct", "numbers", "english", "nospace"]

_DIGITS = "영일이삼사오육칠팔구"
_UNITS = ["", "십", "백", "천"]
_BIG = ["", "만", "억", "조"]


def _read_under_10000(n: int) -> str:
    out = []
    for i, d in enumerate(reversed(str(n))):
        d = int(d)
        if d == 0:
            continue
        unit = _UNITS[i]
        digit = "" if (d == 1 and unit) else _DIGITS[d]
        out.append(digit + unit)
    return "".join(reversed(out))


def sino_korean(num: str) -> str:
    n = int(num)
    if n == 0:
        return "영"
    parts, i = [], 0
    while n > 0:
        chunk = n % 10000
        if chunk:
            r = _read_under_10000(chunk)
            if i == 1 and chunk == 1:  # 10000 -> 만, not 일만
                r = ""
            parts.append(r + _BIG[i])
        n //= 10000
        i += 1
    return "".join(reversed(parts))


def normalize(text: str, step: str) -> str:
    if step not in STEPS:
        raise ValueError(step)
    text = unicodedata.normalize("NFC", text).strip()
    idx = STEPS.index(step)
    if idx >= 1:
        text = re.sub(r"[^\w\s]", " ", text)
        text = re.sub(r"\s+", " ", text).strip()
    if idx >= 2:
        text = re.sub(r"\d+", lambda m: sino_korean(m.group()) if len(m.group()) <= 16 else m.group(), text)
    if idx >= 3:
        text = text.lower()
    if idx >= 4:
        text = text.replace(" ", "")
    return text


if __name__ == "__main__":
    s = "오늘 2026년 12월 13일, Whisper 모델을 10000번 테스트했다!"
    for st in STEPS:
        print(f"{st:8s} {normalize(s, st)}")
