"""Stability (CV) of the run times for each configuration.

The notebooks timed 3 repeats per batch but saved only their mean and sd, so the 3 total
run times cannot be rebuilt and the exact CV of the total cannot be computed.
This script adds what the saved data does support:

  cv_mean_pct         average per-batch CV: mean(sd / mean) * 100  (cv_mean as a percentage)
  cv_max_pct          worst single batch:   max(sd / mean) * 100
  cv_total_est_pct    estimate, if repeat noise is independent from batch to batch:
                      sqrt(sum(sd^2)) / sum(mean) * 100
  cv_total_upper_pct  upper limit, true whatever the noise is like, because the sd of a
                      sum can never be larger than the sum of the sds:
                      sum(sd) / sum(mean) * 100

Reads results/analysis/summary_by_config.csv and the raw CSVs (never writes to them) and
saves results/analysis/summary_by_config_cv_pct.csv.
"""
import glob

import numpy as np
import pandas as pd

PATTERNS = {"CPU": "results/cpu/openblas_64p_batch*.csv", "GPU": "results/gpu/mps_64p_*.csv"}
SUMMARY_PATH = "results/analysis/summary_by_config.csv"
OUT_PATH = "results/analysis/summary_by_config_cv_pct.csv"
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
batches["cv_pct"] = batches["batch_stdev"] / batches["batch_mean"] * 100   # CV of one batch
g = batches.groupby(CONFIG)
cv = pd.DataFrame({
    "cv_mean_pct": g["cv_pct"].mean(),
    "cv_max_pct": g["cv_pct"].max(),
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



def where(config):
    device, thread, batch = config
    return f"batch {batch}" if device == "GPU" else f"thread {thread}, batch {batch}"


for device, d in cv.groupby(level="device"):
    print(f"\n{device} ({len(d)} configurations)")
    print(f"  median cv_mean_pct:     {d['cv_mean_pct'].median():.3f}%")
    for column in ("cv_mean_pct", "cv_max_pct", "cv_total_upper_pct"):
        print(f"  {'max ' + column + ':':<24}{d[column].max():.3f}%  ({where(d[column].idxmax())})")
print(f"\nsaved {OUT_PATH}")
