"""HW4 utilities: validation split, answer normalization, prompts, code execution.

Rule check: nothing in here computes an answer from the problem text.
The model produces either a number (text) or Python code; we only
(a) execute the model's code and (b) write the model's number in the
canonical format required by the competition.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
from collections import Counter
from fractions import Fraction

import pandas as pd

SEED = 42

# ----------------------------------------------------------------------------
# Validation split
# ----------------------------------------------------------------------------

def make_split(train: pd.DataFrame, val_frac: float = 0.2, seed: int = SEED):
    """Stratified by skill, so every skill is present in val in the same proportion.
    Returns (train_part, val_part). Fixed seed -> the same split in every notebook."""
    val = train.groupby("skill").sample(frac=val_frac, random_state=seed)
    tr = train.drop(val.index)
    return tr.reset_index(drop=True), val.reset_index(drop=True)


# ----------------------------------------------------------------------------
# Canonical answer format
# ----------------------------------------------------------------------------
_NUM = r"-?\d[\d\s  ]*(?:[.,]\d+)?"


def _clean_num(s: str) -> str:
    s = re.sub(r"[\s  ]", "", s)
    return s.replace(",", ".")


def to_fraction(x) -> Fraction | None:
    """Anything the model returns (int, float, Fraction, '17,7', '1 220', '9/10', '2 1/2') -> Fraction."""
    if x is None:
        return None
    if isinstance(x, bool):
        return None
    if isinstance(x, Fraction):
        return x
    if isinstance(x, int):
        return Fraction(x)
    if isinstance(x, float):
        if x != x or x in (float("inf"), float("-inf")):
            return None
        # float noise like 0.30000000000000004 -> 3/10
        return Fraction(x).limit_denominator(10**7)
    s = str(x).strip().rstrip(".").strip()
    s = s.replace("−", "-").replace("–", "-")
    # mixed number "2 1/2"
    m = re.fullmatch(r"(-?\d+)\s+(\d+)\s*/\s*(\d+)", s)
    if m:
        w, a, b = map(int, m.groups())
        if b == 0:
            return None
        return Fraction(w) + (Fraction(a, b) if w >= 0 else -Fraction(a, b))
    m = re.fullmatch(rf"({_NUM})\s*/\s*({_NUM})", s)
    if m:
        a, b = (Fraction(_clean_num(g)) for g in m.groups())
        return a / b if b != 0 else None
    m = re.fullmatch(_NUM, s)
    if m:
        try:
            return Fraction(_clean_num(s))
        except ValueError:
            return None
    return None


def _terminating(f: Fraction) -> bool:
    d = f.denominator
    for p in (2, 5):
        while d % p == 0:
            d //= p
    return d == 1


def format_answer(f: Fraction | None, statement: str) -> str | None:
    """Canonical format. The decimal-vs-fraction choice follows the convention
    observed in train.csv (checked on all 1526 rows, 0 exceptions):
    a non-integer answer is a decimal if the statement itself contains a decimal
    number (e.g. '8,586'), otherwise it's a reduced fraction a/b."""
    if f is None:
        return None
    if f.denominator == 1:
        return str(f.numerator)
    has_decimal = re.search(r"\d,\d", statement) is not None
    if has_decimal and _terminating(f):
        # exact decimal expansion, no trailing zeros
        sign = "-" if f < 0 else ""
        f = abs(f)
        k = 0
        while (f * 10**k).denominator != 1:
            k += 1
        n = (f * 10**k).numerator
        s = str(n).rjust(k + 1, "0")
        return f"{sign}{s[:-k]}.{s[-k:]}".rstrip("0").rstrip(".")
    return f"{f.numerator}/{f.denominator}"  # Fraction is always in lowest terms


# ----------------------------------------------------------------------------
# Parsing model text output
# ----------------------------------------------------------------------------
_ANS_RE = re.compile(r"Відповідь\s*[:：]?\s*\**\s*(.+)", re.IGNORECASE)
_NUM_IN_TEXT = re.compile(rf"(-?\d+\s+\d+\s*/\s*\d+|{_NUM}\s*/\s*{_NUM}|{_NUM})")


def parse_text_answer(text: str) -> Fraction | None:
    """Take the number after the LAST 'Відповідь:'; fall back to the last number in the text."""
    if not text:
        return None
    text = text.replace("\\frac{", "").replace("}{", "/")  # crude LaTeX \frac{a}{b}
    hits = _ANS_RE.findall(text)
    candidates = [hits[-1]] if hits else [text]
    for chunk in candidates:
        nums = _NUM_IN_TEXT.findall(chunk)
        if nums:
            # after 'Відповідь:' the first number is the answer; in free text, the last one
            return to_fraction((nums[0] if hits else nums[-1]).strip())
    return None


# ----------------------------------------------------------------------------
# Tool use: execute model-written Python
# ----------------------------------------------------------------------------
_CODE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL)

_RUNNER = """
import sys, math, json
from fractions import Fraction
__ns = {"Fraction": Fraction, "math": math}
exec(compile(open(sys.argv[1], encoding="utf-8").read(), "solution", "exec"), __ns)
a = __ns.get("answer", None)
if isinstance(a, Fraction): out = f"{a.numerator}/{a.denominator}"
elif isinstance(a, (int, float, str)): out = repr(a) if isinstance(a, float) else str(a)
else: out = None
print("__ANSWER__" + json.dumps(out))
"""


def extract_code(text: str) -> str | None:
    blocks = _CODE_RE.findall(text or "")
    if blocks:
        return blocks[-1]
    # unterminated block (hit max_tokens or stop string)
    m = re.search(r"```(?:python|py)?\s*\n(.*)", text or "", re.DOTALL)
    return m.group(1) if m else None


def run_code(code: str, timeout: float = 5.0) -> tuple[Fraction | None, str]:
    """Runs model code in a separate process (timeout protects against infinite loops).
    The code must assign the result to a variable `answer`."""
    if not code:
        return None, "no_code"
    code = re.sub(r"^\s*print\(.*\)\s*$", "", code, flags=re.MULTILINE)  # prints are noise
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as f:
        f.write(code)
        path = f.name
    try:
        r = subprocess.run([sys.executable, "-c", _RUNNER, path],
                           capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return None, "timeout"
    if r.returncode != 0:
        last = (r.stderr.strip().splitlines() or ["error"])[-1]
        return None, "error: " + last[:200]
    m = re.search(r"__ANSWER__(.*)", r.stdout)
    if not m:
        return None, "no_answer_var"
    val = json.loads(m.group(1))
    if val is None:
        return None, "answer_not_number"
    if re.fullmatch(r"-?\d+\.\d*(e-?\d+)?|-?\d+e-?\d+", val):  # a float repr -> remove float noise
        return to_fraction(float(val)), "ok"
    f = to_fraction(val)
    return f, ("ok" if f is not None else "answer_not_number")


# ----------------------------------------------------------------------------
# Prompts
# ----------------------------------------------------------------------------
FORMAT_RULES = (
    "Відповідь — одне число без одиниць вимірювання. "
    "Десятковий дріб пиши через кому або крапку, звичайний дріб — як a/b."
)

PROMPT_DIRECT = (
    "Розв'яжи задачу з математики для 5 класу.\n"
    "Задача: {statement}\n\n"
    f"{FORMAT_RULES} Не пиши розв'язання, напиши лише рядок:\nВідповідь: <число>"
)

PROMPT_COT = (
    "Розв'яжи задачу з математики для 5 класу. Міркуй крок за кроком, "
    "кожну арифметичну дію записуй окремо й перевіряй.\n"
    "Задача: {statement}\n\n"
    f"{FORMAT_RULES} В останньому рядку напиши:\nВідповідь: <число>"
)

PROMPT_PLAN = (
    "Розв'яжи задачу з математики для 5 класу.\n"
    "Задача: {statement}\n\n"
    "Спочатку коротко склади план: що відомо, що треба знайти, які дії потрібні. "
    "Потім виконай план по кроках, кожну арифметичну дію записуй окремо й перевіряй.\n"
    f"{FORMAT_RULES} В останньому рядку напиши:\nВідповідь: <число>"
)

# Tool use (program-of-thought). The two examples are made-up problems written for
# the prompt, not taken from train/test.
PROMPT_POT = '''Розв'яжи задачу з математики для 5 класу, написавши код на Python.
Правила:
- Спочатку одним-двома реченнями поясни, що треба обчислити.
- Потім напиши код у блоці ```python ... ```.
- Десяткові числа записуй як Fraction("2.75") (кома в умові = крапка в коді), щоб не було похибок округлення.
- Не обчислюй нічого в голові: усі дії роби в коді.
- Результат запиши у змінну answer. Не використовуй input().

Приклад 1.
Задача: У магазині було 1250 кг яблук. Продали 3 ящики по 18,5 кг. Скільки кілограмів яблук лишилося?
Треба відняти від 1250 масу трьох ящиків.
```python
sold = 3 * Fraction("18.5")
answer = 1250 - sold
```

Приклад 2.
Задача: Скоротіть дріб 42/56 повністю. Який чисельник має скорочений дріб?
Треба поділити чисельник і знаменник на їхній НСД і взяти новий чисельник.
```python
import math
g = math.gcd(42, 56)
answer = 42 // g
```

Задача: {statement}
'''


# Short prompt for the fine-tuned model: the format is learned from training data,
# so no in-context examples are needed (shorter prompt = faster training and inference).
PROMPT_POT_SFT = (
    "Розв'яжи задачу з математики для 5 класу, написавши код на Python. "
    "Результат запиши у змінну answer.\n"
    "Задача: {statement}"
)

# Teacher prompt for problems the teacher failed on the first pass: the dataset's hints are added.
# Only used on train rows (hints exist only in train.csv).
PROMPT_POT_HINTS = PROMPT_POT.replace(
    "Задача: {statement}\n", "Задача: {statement}\nПідказки вчителя: {hints}\n")


def build_fewshot_messages(statement: str, skill: str, pool: pd.DataFrame, k: int = 3,
                           seed: int = SEED) -> list[dict]:
    """Few-shot: k solved examples of the SAME skill from the train part (never from val/test).
    The assistant turns show intermediate results (steps column) + the answer."""
    cand = pool[pool.skill == skill]
    if len(cand) == 0:
        cand = pool
    ex = cand.sample(min(k, len(cand)), random_state=seed)
    msgs = []
    for _, r in ex.iterrows():
        steps = json.loads(r.steps) if isinstance(r.steps, str) else []
        sol = (f"Проміжні результати: {', '.join(map(str, steps))}.\n" if steps else "")
        msgs.append({"role": "user", "content": PROMPT_COT.format(statement=r.statement)})
        msgs.append({"role": "assistant", "content": f"{sol}Відповідь: {r.answer}"})
    msgs.append({"role": "user", "content": PROMPT_COT.format(statement=statement)})
    return msgs


def build_messages(strategy: str, row, pool: pd.DataFrame | None = None) -> list[dict]:
    if strategy == "direct":
        return [{"role": "user", "content": PROMPT_DIRECT.format(statement=row.statement)}]
    if strategy == "cot":
        return [{"role": "user", "content": PROMPT_COT.format(statement=row.statement)}]
    if strategy == "plan":
        return [{"role": "user", "content": PROMPT_PLAN.format(statement=row.statement)}]
    if strategy == "fewshot":
        return build_fewshot_messages(row.statement, row.skill, pool)
    if strategy == "pot":
        return [{"role": "user", "content": PROMPT_POT.format(statement=row.statement)}]
    if strategy == "pot_sft":
        return [{"role": "user", "content": PROMPT_POT_SFT.format(statement=row.statement)}]
    if strategy == "pot_hints":
        hints = " ".join(json.loads(row.hints)) if isinstance(row.hints, str) else ""
        return [{"role": "user", "content": PROMPT_POT_HINTS.format(statement=row.statement, hints=hints)}]
    raise ValueError(strategy)


def clean_teacher_output(text: str) -> str:
    """Qwen3 in non-thinking mode may still emit an empty <think></think> block."""
    return re.sub(r"<think>.*?</think>\s*", "", text or "", flags=re.DOTALL).strip()


def answer_from_output(strategy: str, text: str, statement: str) -> tuple[str | None, str]:
    """Model output -> (canonical answer, status)."""
    if strategy.startswith("pot"):
        val, status = run_code(extract_code(text))
        if val is None:  # model may still have written a number in text
            fb = parse_text_answer(text)
            if fb is not None and "Відповідь" in text:
                return format_answer(fb, statement), status + "|text_fallback"
        return format_answer(val, statement), status
    val = parse_text_answer(text)
    return format_answer(val, statement), ("ok" if val is not None else "no_answer")


def majority_vote(answers: list[str | None]) -> str | None:
    vals = [a for a in answers if a is not None]
    return Counter(vals).most_common(1)[0][0] if vals else None


def match_typical_error(pred: str | None, typical_errors: str) -> str | None:
    """If a wrong prediction equals one of the dataset's typical wrong answers, return that error id
    (e.g. 'wrong_direction'). Useful for error analysis: 'which misconception did the model have?'."""
    if pred is None or not isinstance(typical_errors, str):
        return None
    try:
        errs = json.loads(typical_errors)
    except json.JSONDecodeError:
        return None
    for e in errs:
        if str(e.get("value")) == str(pred):
            return e.get("id")
    return None


def per_skill_accuracy(df: pd.DataFrame, pred_col: str = "pred") -> pd.DataFrame:
    d = df.assign(correct=(df[pred_col].astype(str) == df["answer"].astype(str)))
    out = d.groupby(["skill", "skill_title"]).correct.agg(["mean", "size"]).reset_index()
    return out.sort_values("mean")
