"""Compare random and lineage-aware split performance."""

from pathlib import Path
import pandas as pd

folder = Path("results/model_experiments")

df = pd.read_csv(folder / "repeat_level_summary.csv")

metrics = [
    "recall",
    "precision",
    "f1",
    "specificity",
    "balanced_accuracy",
    "average_precision",
]

comparison = df.pivot(
    index=[
        "feature_set",
        "model",
        "strategy",
        "susceptible_share",
    ],
    columns="split",
    values=[f"{m}_mean" for m in metrics],
)

comparison.columns = [
    f"{metric}_{split.replace('-', '_').lower()}"
    for metric, split in comparison.columns
]

comparison = comparison.reset_index()

for metric in metrics:
    random_col = f"{metric}_mean_random"
    lineage_col = f"{metric}_mean_lineage_aware"

    if random_col in comparison and lineage_col in comparison:
        comparison[f"{metric}_difference"] = (
            comparison[random_col] - comparison[lineage_col]
        )

output = folder / "split_comparison.csv"
comparison.to_csv(output, index=False)

print("========== RANDOM VS LINEAGE-AWARE ==========")
print("Comparisons:", len(comparison))
print("Saved:", output)

print("\nLargest recall differences:")
print(
    comparison.reindex(
        comparison["recall_difference"].abs().sort_values(
            ascending=False
        ).index
    )[
        [
            "feature_set",
            "model",
            "strategy",
            "susceptible_share",
            "recall_mean_random",
            "recall_mean_lineage_aware",
            "recall_difference",
        ]
    ].head(10).to_string(index=False)
)

print("\nSPLIT COMPARISON COMPLETE")
