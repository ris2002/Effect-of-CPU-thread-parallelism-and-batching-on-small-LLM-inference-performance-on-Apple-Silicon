"""List every wrong answer for each batch size, Apple Silicon CPU and GPU.

For each wrong question: the option the model chose, the correct option, and the
full answer it generated. Reads the raw CSVs and the prompt file (never writes to
them) and saves results/analysis/false_answers.csv.
"""
import glob
import json
import re

import pandas as pd

# Apple Silicon only: OpenBLAS = CPU, MPS = GPU
PATTERNS = {"CPU": "results/cpu/openblas_64p_batch*.csv", "GPU": "results/gpu/mps_64p_*.csv"}
PROMPT_FILE = "prompts_arc64_balanced.json"
OUT_PATH = "results/analysis/false_answers.csv"

with open(PROMPT_FILE) as f:
    data = json.load(f)


def split_prompt(prompt):
    # option lines look like "A. some text"; everything before the first one is the question
    options = dict(re.findall(r"^([A-E1-5])\. (.*)$", prompt, re.M))
    question = re.split(r"^[A-E1-5]\. ", prompt, maxsplit=1, flags=re.M)[0].strip()
    return question, options


frames = []
for device, pattern in PATTERNS.items():
    # skip derived *_summary.csv files, they have no per-question rows
    paths = [p for p in sorted(glob.glob(pattern)) if not p.endswith("_summary.csv")]
    if not paths:
        raise FileNotFoundError(f"no files match {pattern}")
    for path in paths:
        d = pd.read_csv(path)
        d["device"] = device
        if "thread" not in d.columns:   # GPU runs have no thread setting
            d["thread"] = 0
        frames.append(d)
df = pd.concat(frames, ignore_index=True)

# prompt_id is the position in the prompt file; check the keys agree before joining on it
file_keys = df["prompt_id"].map(lambda i: data["answer_keys"][i])
if not (file_keys == df["key"]).all():
    raise ValueError(f"answer keys in the CSVs do not match {PROMPT_FILE}")

wrong = df[df["pred"] != df["key"]]

# one row per device + batch size + question; thread counts that gave the same answer
# are merged, and a different answer at some thread count would get its own row
rows = []
groups = wrong.groupby(["device", "batch_size", "prompt_id", "pred", "answer"], dropna=False)
for (device, batch, pid, pred, answer), g in groups:
    question, options = split_prompt(data["prompts"][pid])
    key = data["answer_keys"][pid]
    rows.append({
        "device": device,
        "batch_size": batch,
        "threads": "-" if device == "GPU" else ",".join(map(str, sorted(g["thread"].unique()))),
        "prompt_id": pid,                 # starts at 0
        "arc_id": data["ids"][pid],
        "question": question,
        "model_option": pred,
        "model_option_text": options.get(pred, ""),
        "correct_option": key,
        "correct_option_text": options.get(key, ""),
        "generated_answer": answer,
    })
out = pd.DataFrame(rows).sort_values(["device", "batch_size", "prompt_id"])
out.to_csv(OUT_PATH, index=False)

for (device, batch), g in out.groupby(["device", "batch_size"]):
    print(f"\n{device} batch {batch}: {g['prompt_id'].nunique()} wrong")
    for _, r in g.iterrows():
        print(f"  Q{r['prompt_id']:<3} model {r['model_option']}. {r['model_option_text'][:45]:<45} "
              f"| correct {r['correct_option']}. {r['correct_option_text'][:45]}")

print(f"\nsaved {len(out)} rows to {OUT_PATH}")
