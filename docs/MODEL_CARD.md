---
base_model: INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0
library_name: peft
license: gemma
language:
- uk
tags:
- lora
- unsloth
- math
- program-of-thought
- distillation
datasets: []
pipeline_tag: text-generation
---

# MamayLM-4B · Ukrainian grade-5 math · program-of-thought LoRA

LoRA adapter for [MamayLM-Gemma-3-4B-IT-v1.0](https://huggingface.co/INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0)
that solves Ukrainian grade-5 math word problems by **writing a short Python program**; the program is executed
and its `answer` variable is the prediction. Made for Homework 4 of the UCU Artificial Intelligence 2026 course
(Kaggle competition "Ukrainian School Math with Small LLMs").

Merged 16-bit weights: [nastyashopska/MamayLM-4B-uk-math-pot](https://huggingface.co/nastyashopska/MamayLM-4B-uk-math-pot)
Code: https://github.com/Shopska/HW_4_Shopska

## Results

Validation split: 20% of the competition `train.csv` (306 problems, stratified by skill, `seed=42`);
these problems were never used to build the training data.

| model | prompting | val accuracy |
|---|---|---|
| MamayLM (base) | chain-of-thought | 82.7% |
| MamayLM (base) | program-of-thought, few-shot (2 examples) | 90.2% |
| MamayLM (base) | program-of-thought + self-consistency (5 samples) | 93.5% |
| Qwen3-4B (teacher, reference only) | program-of-thought | 97.1% |
| **this adapter** | program-of-thought, zero-shot, greedy | **99.7%** |

Kaggle public leaderboard (30% of the test set): **0.98689**.

## Training data (synthetic, distilled from an open teacher)

1. Problems: the 1,220 training problems of the competition `train.csv` that are **not** in the validation split.
2. Teacher: [Qwen/Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B), non-thinking mode, vLLM, float16.
   For every problem it wrote 4 solutions (temperature 0.7, top-p 0.95) in the format
   "one-sentence plan + Python code that assigns `answer`".
3. Verification (rejection sampling): every program was executed in a separate process; a solution was kept
   only if its answer equals the gold answer. 96.1% of the samples passed; 1,207 / 1,220 problems got at least one
   verified solution. The remaining 13 problems were re-prompted with the hints from `train.csv` (6 samples) and all
   13 were solved.
4. Exact duplicate programs were removed; at most 2 solutions per problem were kept → **1,715 examples**.

The student is trained with a short prompt without in-context examples or hints:

```
Розв'яжи задачу з математики для 5 класу, написавши код на Python. Результат запиши у змінну answer.
Задача: {statement}
```

No proprietary models and no external copies of the dataset were used.

## Training setup

| | |
|---|---|
| framework | Unsloth + TRL `SFTTrainer` |
| hardware | 1 × NVIDIA T4 (Kaggle), float16 |
| LoRA | r = 16, alpha = 16, dropout = 0; attention + MLP of the language model; vision tower frozen |
| optimisation | 2 epochs, lr 2e-4 (linear decay, 5% warmup), AdamW 8-bit, weight decay 0.01, effective batch 16 |
| sequence length | 1,024 tokens; loss only on the assistant response |
| result | final train loss 0.173, 9.9 min |

## How to use

```python
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

repo = "nastyashopska/MamayLM-4B-uk-math-pot"
tok = AutoTokenizer.from_pretrained(repo)
# T4 has no bfloat16 and Gemma 3 overflows in float16: use bfloat16 on newer GPUs, float32 on T4
model = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.bfloat16, device_map="auto")

prompt = ("Розв'яжи задачу з математики для 5 класу, написавши код на Python. "
          "Результат запиши у змінну answer.\nЗадача: Округли число 468742 до тисяч.")
ids = tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True,
                              return_tensors="pt", return_dict=True).to(model.device)
out = model.generate(**ids, max_new_tokens=400, do_sample=False)
print(tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True))
# then run the Python block (in a sandbox, with a timeout) and read `answer`
```

## Limitations

- Specialised on the problem types of this competition (29 grade-5 skills); not a general math model.
- The generated code must be executed; run it in an isolated process with a timeout.
- Code removes arithmetic slips but not wrong logic: the single validation error is rounding 468,742 to thousands
  by truncation (468,000 instead of 469,000).
