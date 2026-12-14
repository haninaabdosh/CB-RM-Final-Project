"""Aggregate pooled metrics across the three experimental repeats."""

from pathlib import Path
import pandas as pd

folder = Path("results/model_experiments")

source = folder / "pooled_repeat_metrics.csv"
output = folder / "repeat_level_summary.csv"

df = pd.read_csv(source)

group_cols = [
    "feature_set",
    "model",
    "strategy",
    "susceptible_share",
    "split",
]

metrics = [
    "recall",
    "precision",
    "f1",
    "specificity",
    "balanced_accuracy",
    "average_precision",
]

rows = []

for key, group in df.groupby(group_cols, sort=False):
    row = dict(zip(group_cols, key))

    row["n_repeats"] = group["repeat"].nunique()

    for metric in metrics:
        row[f"{metric}_mean"] = group[metric].mean()
        row[f"{metric}_sd"] = (
            group[metric].std(ddof=1)
            if group[metric].nunique() > 1
            else 0.0
        )

    rows.append(row)

summary = pd.DataFrame(rows)
summary.to_csv(output, index=False)

print("========== REPEAT-LEVEL SUMMARY ==========")
print("Conditions:", len(summary))
print("Expected:", 3 * 2 * 3 * 4 * 2)
print("Output:", output)

print("\nExample results:")
print(summary.head(10).to_string(index=False))

assert len(summary) == 144
assert (summary["n_repeats"] == 3).all()

print("\nREPEAT-LEVEL AGGREGATION PASSED")
