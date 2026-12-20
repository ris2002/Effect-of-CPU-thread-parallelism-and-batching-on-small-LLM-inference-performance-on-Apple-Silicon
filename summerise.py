import glob
import pandas as pd

COMMON = [1, 2, 3, 4, 6, 8, 12]
rows = []

for path in sorted(glob.glob("results/cpu/openblas_64p_batch*.csv")):
    df = pd.read_csv(path)
    B = int(df["batch_size"].iloc[0])

   
    per_batch = df.drop_duplicates(["thread", "batch_start"])
    total = per_batch.groupby("thread")["batch_mean"].sum()
    tokens = df.groupby("thread")["new_tokens"].sum()

    t1 = total.loc[1]
    total = total[total.index.isin(COMMON)]
    n_best = total.idxmin()
    s_best = t1 / total.loc[n_best]
    s_12 = t1 / total.loc[12]

    rows.append({
        "Batch size": B,
        "Time at 1 thread (s)": round(t1, 2),
        "Best threads": n_best,
        "Best speedup": round(s_best, 2),
        "Efficiency at best (%)": round(s_best / n_best * 100, 2),
        "Serial fraction at 12 (%)": round((12 / s_12 - 1) / 11 * 100, 2),
        "Throughput at best (tok/s)": round(tokens.loc[n_best] / total.loc[n_best], 2),
        "Accuracy (%)": round(df[df["thread"] == 1]["correct"].mean() * 100, 2),
        "Answers identical": df.groupby("prompt_id")["answer"].nunique().max() == 1,
    })

table = pd.DataFrame(rows).sort_values("Batch size")
print(table.to_string(index=False))
table.to_csv("results/cpu/summary_table.csv", index=False)