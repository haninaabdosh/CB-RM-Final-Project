from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold

N_SPLITS = 3
N_REPEATS = 3
SEED = 42

base = Path(__file__).resolve().parent

input_file = base / "processed_data/lineage/lineage_clusters.csv"
output_file = base / "processed_data/folds/random_folds_repeated_preview.csv"
summary_file = base / "processed_data/folds/random_folds_repeated_summary.csv"

df = pd.read_csv(input_file, dtype={"genome_id": str})

required = {"genome_id", "cluster_id", "label"}
if not required.issubset(df.columns):
    raise ValueError(f"Missing columns: {required - set(df.columns)}")

if df["genome_id"].duplicated().any():
    raise ValueError("Duplicate genome IDs found.")

if not df["label"].isin(["Susceptible", "Resistant"]).all():
    raise ValueError("Unexpected or missing labels.")

y = df["label"].eq("Susceptible").astype(int).to_numpy()

splitter = RepeatedStratifiedKFold(
    n_splits=N_SPLITS,
    n_repeats=N_REPEATS,
    random_state=SEED
)

assignments = []
summaries = []

for split_number, (train_idx, test_idx) in enumerate(
    splitter.split(np.zeros(len(df)), y)
):
    repeat = split_number // N_SPLITS
    fold = split_number % N_SPLITS

    train = df.iloc[train_idx]
    test = df.iloc[test_idx].copy()

    train_groups = set(train["cluster_id"])
    test_groups = set(test["cluster_id"])
    overlap = train_groups & test_groups

    test["repeat"] = repeat
    test["fold"] = fold
    assignments.append(
        test[["repeat", "genome_id", "label", "cluster_id", "fold"]]
    )

    n_s = test["label"].eq("Susceptible").sum()
    n_r = test["label"].eq("Resistant").sum()

    summaries.append({
        "repeat": repeat,
        "fold": fold,
        "test_genomes": len(test),
        "susceptible": n_s,
        "resistant": n_r,
        "susceptible_pct": round(100 * n_s / len(test), 2),
        "test_lineages": test["cluster_id"].nunique(),
        "train_lineages": len(train_groups),
        "shared_lineages": len(overlap),
        "test_genomes_in_shared_lineages": int(
            test["cluster_id"].isin(overlap).sum()
        )
    })

    print(
        f"Repeat {repeat + 1}, fold {fold}: "
        f"test={len(test)}, "
        f"susceptible={n_s}, resistant={n_r}, "
        f"shared lineages={len(overlap)}"
    )

combined = pd.concat(assignments, ignore_index=True)
summary = pd.DataFrame(summaries)

# Every genome must appear once as test data in each repeat.
for repeat in range(N_REPEATS):
    part = combined[combined["repeat"] == repeat]

    if len(part) != len(df):
        raise RuntimeError(f"Incorrect test row count in repeat {repeat + 1}.")

    if part["genome_id"].nunique() != len(df):
        raise RuntimeError(f"Duplicate or missing test genomes in repeat {repeat + 1}.")

    if set(part["genome_id"]) != set(df["genome_id"]):
        raise RuntimeError(f"Genome coverage failure in repeat {repeat + 1}.")

# Every repeat must have exactly three test folds.
if combined.groupby("repeat")["fold"].nunique().ne(N_SPLITS).any():
    raise RuntimeError("Incorrect number of folds.")

output_file.parent.mkdir(parents=True, exist_ok=True)
combined.to_csv(output_file, index=False)
summary.to_csv(summary_file, index=False)

print("\nRANDOM FOLD SUMMARY")
print(summary.to_string(index=False))

print("\nVALIDATION")
print("All genomes tested exactly once per repeat.")
print("Three folds per repeat.")
print("Stratified random splitting completed.")
print("Lineage overlap is measured, not prohibited.")

print("\nSaved:")
print(output_file)
print(summary_file)
