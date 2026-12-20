"""Stability (CV) of the total run time for each configuration.

The notebooks timed 3 repeats per batch but saved only their mean and sd, so the 3 total
run times cannot be rebuilt and the exact CV of the total cannot be computed.
This script adds what the saved data does support:

  cv_total_est_pct    estimate, if repeat noise is independent from batch to batch:
                      sqrt(sum(sd^2)) / sum(mean) * 100
  cv_total_upper_pct  upper limit, true whatever the noise is like, because the sd of a
                      sum can never be larger than the sum of the sds:
                      sum(sd) / sum(mean) * 100

Reads results/analysis/summary_by_config.csv and the raw CSVs (never writes to them) and
saves results/analysis/summary_by_config_cv.csv.
"""
import glob

import numpy as np
import pandas as pd

PATTERNS = {"CPU": "results/cpu/openblas_64p_batch*.csv", "GPU": "results/gpu/mps_64p_*.csv"}
SUMMARY_PATH = "results/analysis/summary_by_config.csv"
OUT_PATH = "results/analysis/summary_by_config_cv.csv"
CONFIG = ["device", "thread", "batch_size"]

frames = []
for device, pattern in PATTERNS.items():
    for path in sorted(glob.glob(pattern)):
        if path.endswith("_summary.csv"):
            continue
        d = pd.read_csv(path)
        d["device"] = device
        if "thread" not in d.columns:   # GPU runs have no thread setting
            d["thread"] = 0
        frames.append(d)
raw = pd.concat(frames, ignore_index=True)

# batch_mean / batch_stdev are repeated on every prompt row, so keep one row per batch
batches = raw.drop_duplicates(CONFIG + ["batch_start"]).copy()
batches["var"] = batches["batch_stdev"] ** 2
g = batches.groupby(CONFIG)
cv = pd.DataFrame({
    "cv_total_est_pct": np.sqrt(g["var"].sum()) / g["batch_mean"].sum() * 100,
    "cv_total_upper_pct": g["batch_stdev"].sum() / g["batch_mean"].sum() * 100,
})

# read the old table as text so its existing columns are written back unchanged
old = pd.read_csv(SUMMARY_PATH, dtype=str, keep_default_na=False)
keys = [(d, int(float(t or 0)), int(b)) for d, t, b in zip(old["device"], old["thread"], old["batch_size"])]
if len(set(keys)) != len(cv) or set(keys) != set(cv.index):
    raise ValueError("configurations in the summary and the raw CSVs do not match")
for column in cv.columns:
    old[column] = [cv.loc[k, column] for k in keys]
old.to_csv(OUT_PATH, index=False)

for column in cv.columns:
    print(f"\n{column}")
    for device, s in cv[column].groupby(level="device"):
        _, thread, batch = s.idxmax()
        where = f"batch {batch}" if device == "GPU" else f"thread {thread}, batch {batch}"
        print(f"  {device}: min {s.min():.3f}%  median {s.median():.3f}%  max {s.max():.3f}% ({where})")
print(f"\nsaved {OUT_PATH}")
