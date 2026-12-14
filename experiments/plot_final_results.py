from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# --------------------------------------------------
# Paths and configuration
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

INPUT = ROOT / "results/model_experiments/pooled_repeat_metrics.csv"
OUTPUT = ROOT / "results/figures"

OUTPUT.mkdir(parents=True, exist_ok=True)

SHARES = [5, 10, 20, 50]

STRATEGIES = [
    "Baseline",
    "ClassWeighting",
    "SMOTEN"
]

METRICS = [
    "recall",
    "specificity",
    "balanced_accuracy",
    "f1",
    "precision",
    "average_precision"
]


# --------------------------------------------------
# Load and validate data
# --------------------------------------------------

df = pd.read_csv(INPUT)

required = {
    "feature_set",
    "model",
    "strategy",
    "susceptible_share",
    "split",
    "repeat",
    *METRICS
}

missing = required - set(df.columns)

if missing:
    raise ValueError(f"Missing required columns: {sorted(missing)}")

if not set(df["split"].unique()) == {"Random", "Lineage-aware"}:
    raise ValueError("Unexpected split labels.")

if not set(df["strategy"].unique()) == set(STRATEGIES):
    raise ValueError("Unexpected balancing strategy labels.")

if sorted(df["susceptible_share"].unique()) != SHARES:
    raise ValueError("Unexpected susceptible training shares.")

print("Loaded:", len(df), "rows")
print("Repeats:", sorted(df["repeat"].unique()))
print("Feature sets:", sorted(df["feature_set"].unique()))
print("Models:", sorted(df["model"].unique()))


# --------------------------------------------------
# Helper: average configurations within each repeat
# --------------------------------------------------

def repeat_summary(data, group_columns, metric):
    """
    First average configurations within each repeat.
    Then calculate mean and SD across repeats.
    """

    repeat_means = (
        data.groupby(group_columns + ["repeat"])[metric]
        .mean()
        .reset_index()
    )

    summary = (
        repeat_means.groupby(group_columns)[metric]
        .agg(["mean", "std"])
        .reset_index()
    )

    return summary


# --------------------------------------------------
# Figure 1: Susceptible recall vs training prevalence
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(8, 5.5))

for strategy in STRATEGIES:
    subset = df[df["strategy"] == strategy]

    summary = repeat_summary(
        subset,
        ["susceptible_share"],
        "recall"
    )

    summary = summary.sort_values("susceptible_share")

    ax.errorbar(
        summary["susceptible_share"],
        summary["mean"],
        yerr=summary["std"],
        marker="o",
        markersize=7,
        linewidth=2,
        capsize=4,
        label=strategy
    )

ax.set_xlabel("Susceptible genomes in training set (%)")
ax.set_ylabel("Susceptible recall")
ax.set_title("Susceptible Recall Across Training Prevalence Levels")

ax.set_xticks(SHARES)
ax.set_ylim(0, 1.05)
ax.grid(True, alpha=0.3)
ax.legend(title="Balancing strategy")

fig.tight_layout()

fig.savefig(
    OUTPUT / "figure1_susceptible_recall.png",
    dpi=300,
    bbox_inches="tight"
)

fig.savefig(
    OUTPUT / "figure1_susceptible_recall.pdf",
    bbox_inches="tight"
)

plt.close(fig)


# --------------------------------------------------
# Figure 2: Balanced accuracy vs training prevalence
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(8, 5.5))

for strategy in STRATEGIES:
    subset = df[df["strategy"] == strategy]

    summary = repeat_summary(
        subset,
        ["susceptible_share"],
        "balanced_accuracy"
    )

    summary = summary.sort_values("susceptible_share")

    ax.errorbar(
        summary["susceptible_share"],
        summary["mean"],
        yerr=summary["std"],
        marker="o",
        markersize=7,
        linewidth=2,
        capsize=4,
        label=strategy
    )

ax.set_xlabel("Susceptible genomes in training set (%)")
ax.set_ylabel("Balanced accuracy")
ax.set_title("Balanced Accuracy Across Training Prevalence Levels")

ax.set_xticks(SHARES)
ax.set_ylim(0, 1.05)
ax.grid(True, alpha=0.3)
ax.legend(title="Balancing strategy")

fig.tight_layout()

fig.savefig(
    OUTPUT / "figure2_balanced_accuracy.png",
    dpi=300,
    bbox_inches="tight"
)

fig.savefig(
    OUTPUT / "figure2_balanced_accuracy.pdf",
    bbox_inches="tight"
)

plt.close(fig)


# --------------------------------------------------
# Figure 3: Random vs lineage-aware split effects
# --------------------------------------------------

pair_keys = [
    "feature_set",
    "model",
    "strategy",
    "susceptible_share",
    "repeat"
]

paired = df.pivot(
    index=pair_keys,
    columns="split",
    values=METRICS
)

split_records = []

for metric in [
    "recall",
    "specificity",
    "balanced_accuracy",
    "average_precision"
]:

    difference = (
        paired[(metric, "Random")]
        - paired[(metric, "Lineage-aware")]
    )

    temp = difference.rename("difference").reset_index()
    temp["metric"] = metric

    split_records.append(temp)

split_differences = pd.concat(
    split_records,
    ignore_index=True
)

# Average configurations within each repeat.
repeat_split_effects = (
    split_differences.groupby(["repeat", "metric"])["difference"]
    .mean()
    .reset_index()
)

# Summarize the three repeat-level effects.
split_summary = (
    repeat_split_effects.groupby("metric")["difference"]
    .agg(["mean", "std"])
    .reindex([
        "recall",
        "specificity",
        "balanced_accuracy",
        "average_precision"
    ])
)

fig, ax = plt.subplots(figsize=(9, 5.5))

x = np.arange(len(split_summary))

ax.bar(
    x,
    split_summary["mean"] * 100,
    yerr=split_summary["std"] * 100,
    capsize=5
)

ax.axhline(0, linewidth=1, linestyle="--")

ax.set_xticks(x)
ax.set_xticklabels([
    "Recall",
    "Specificity",
    "Balanced accuracy",
    "Average precision"
])

ax.set_ylabel("Random − Lineage-aware (percentage points)")
ax.set_title("Performance Differences Between Split Strategies")

ax.grid(axis="y", alpha=0.3)

fig.tight_layout()

fig.savefig(
    OUTPUT / "figure3_split_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

fig.savefig(
    OUTPUT / "figure3_split_comparison.pdf",
    bbox_inches="tight"
)

plt.close(fig)


# --------------------------------------------------
# Figure 4: Feature set and model comparison
# --------------------------------------------------

heatmap_data = (
    df.groupby([
        "feature_set",
        "model",
        "susceptible_share"
    ])["balanced_accuracy"]
    .mean()
    .reset_index()
)

heatmap_data["combination"] = (
    heatmap_data["feature_set"]
    + " | "
    + heatmap_data["model"]
)

heatmap = heatmap_data.pivot(
    index="combination",
    columns="susceptible_share",
    values="balanced_accuracy"
)

heatmap = heatmap.reindex(columns=SHARES)

fig, ax = plt.subplots(figsize=(9, 5.5))

image = ax.imshow(
    heatmap.values,
    aspect="auto",
    vmin=0,
    vmax=1
)

ax.set_xticks(range(len(SHARES)))
ax.set_xticklabels([f"{share}%" for share in SHARES])

ax.set_yticks(range(len(heatmap.index)))
ax.set_yticklabels(heatmap.index)

ax.set_xlabel("Susceptible genomes in training set")
ax.set_ylabel("Feature set and model")
ax.set_title("Balanced Accuracy by Feature Set, Model, and Training Prevalence")

colorbar = fig.colorbar(image, ax=ax)
colorbar.set_label("Balanced accuracy")

for i in range(heatmap.shape[0]):
    for j in range(heatmap.shape[1]):
        value = heatmap.iloc[i, j]

        ax.text(
            j,
            i,
            f"{value:.3f}",
            ha="center",
            va="center"
        )

fig.tight_layout()

fig.savefig(
    OUTPUT / "figure4_feature_model_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

fig.savefig(
    OUTPUT / "figure4_feature_model_comparison.pdf",
    bbox_inches="tight"
)

plt.close(fig)


# --------------------------------------------------
# Save numerical summaries
# --------------------------------------------------

split_summary.reset_index().to_csv(
    OUTPUT / "figure3_split_effect_summary.csv",
    index=False
)

heatmap.to_csv(
    OUTPUT / "figure4_balanced_accuracy_values.csv"
)

print("\n========== FIGURE GENERATION COMPLETE ==========")

for file in sorted(OUTPUT.iterdir()):
    print(file.name)

print("\nAll figures saved in:", OUTPUT)