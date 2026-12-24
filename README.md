# Effect-of-CPU-thread-parallelism-and-batching-on-small-LLM-inference-performance-on-Apple-Silicon
## Peak measurements and percentages

Bandwidth and compute percentages in `results/analysis/` are calculated by `analysis.py` against the
**measured** peaks in `results/peak/`. Those peaks come from the notebooks in `peak_tests/`.

- `pct_of_measured_bw`: achieved bandwidth ÷ measured peak **read** bandwidth of that device
  (CPU about 125 GB/s, GPU about 126 GB/s).
- `pct_of_measured_compute`: estimated `attained_gflops` ÷ measured peak FP32 compute. For the CPU this
  uses the peak at the same thread count; for the GPU it uses the 4096 × 4096 matmul value.
- `ridge_point`: measured peak compute ÷ measured peak read bandwidth (FLOP/byte).
- `pct_of_theoretical_bw`: the same bandwidth against Apple's theoretical 150 GB/s spec, kept for reference.

The measured peaks are read from the CSVs, not hardcoded, so rerunning the peak tests updates every
percentage. The achieved bandwidth and `attained_gflops` values are estimates (6.17 GB of FP32 weights
read per decode step); the peaks themselves are measured.
