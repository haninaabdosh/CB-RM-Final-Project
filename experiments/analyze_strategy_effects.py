from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "results/model_experiments/pooled_repeat_metrics.csv"
OUT = ROOT / "results/model_experiments"

df = pd.read_csv(INPUT)

metrics = [
    "recall",
    "precision",
    "f1",
    "specificity",
    "balanced_accuracy",
    "average_precision",
]

conditions = [
    "feature_set",
    "model",
    "susceptible_share",
    "split",
    "repeat",
]

# Confirm one result per experimental condition and repeat.
assert not df.duplicated(
    conditions + ["strategy"]
).any(), "Duplicate strategy results detected."

strategies = ["ClassWeighting", "SMOTEN"]
records = []

baseline = df[df["strategy"] == "Baseline"].copy()

for strategy in strategies:
    comparison = df[df["strategy"] == strategy].copy()

    paired = baseline.merge(
        comparison,
        on=conditions,
        suffixes=("_baseline", "_strategy"),
        how="inner",
        validate="one_to_one"
    )

    assert len(paired) == 48 * 3, (
        f"Unexpected number of paired results for {strategy}: "
        f"{len(paired)}"
    )

    for metric in metrics:
        for _, row in paired.iterrows():
            records.append({
                "feature_set": row["feature_set"],
                "model": row["model"],
                "susceptible_share": row["susceptible_share"],
                "split": row["split"],
                "repeat": row["repeat"],
                "comparison": f"{strategy} vs Baseline",
                "metric": metric,
                "baseline_value": row[f"{metric}_baseline"],
                "strategy_value": row[f"{metric}_strategy"],
                "difference": (
                    row[f"{metric}_strategy"]
                    - row[f"{metric}_baseline"]
                )
            })

paired_df = pd.DataFrame(records)

# Every comparison must contain three paired repeats.
group_keys = [
    "feature_set",
    "model",
    "susceptible_share",
    "split",
    "comparison",
    "metric",
]

summary = (
    paired_df.groupby(group_keys)["difference"]
    .agg(
        n_repeats="count",
        mean_difference="mean",
        sd_difference="std",
        minimum_difference="min",
        maximum_difference="max",
    )
    .reset_index()
)

assert (summary["n_repeats"] == 3).all()

# Save detailed repeat-level differences and summaries.
paired_path = OUT / "paired_strategy_differences_by_repeat.csv"
summary_path = OUT / "paired_strategy_effects_summary.csv"

paired_df.to_csv(paired_path, index=False)
summary.to_csv(summary_path, index=False)

print("\nPAIRED STRATEGY ANALYSIS")
print("=" * 65)
print("Input rows:", len(df))
print("Paired comparisons:", len(paired_df))
print("Summary groups:", len(summary))
print("Repeats per comparison:", sorted(summary["n_repeats"].unique()))

print("\nRECALL EFFECTS")
print("-" * 65)

recall = summary[summary["metric"] == "recall"].copy()
recall = recall.sort_values(
    ["susceptible_share", "comparison", "mean_difference"],
    ascending=[True, True, False]
)

print(recall.to_string(index=False))

print("\nOVERALL CHECK")
print("All comparisons have exactly three paired repeats:",
      bool((summary["n_repeats"] == 3).all()))

print("\nSaved:")
print(paired_path.relative_to(ROOT))
print(summary_path.relative_to(ROOT))
