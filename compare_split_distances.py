from pathlib import Path

import numpy as np
import pandas as pd

base = Path(__file__).resolve().parent
data_dir = base / "processed_data"
fold_dir = data_dir / "folds"

group_file = fold_dir / "group_folds_repeated_preview.csv"
random_file = fold_dir / "random_folds_repeated_preview.csv"
ids_file = data_dir / "mash/mash_ids.csv"
matrix_file = data_dir / "mash/mash_distance.npy"

group_df = pd.read_csv(group_file, dtype={"genome_id": str})
random_df = pd.read_csv(random_file, dtype={"genome_id": str})
ids_df = pd.read_csv(ids_file, dtype={"genome_id": str})

id_col = (
    "genome_id"
    if "genome_id" in ids_df.columns
    else ids_df.columns[0]
)

ids = ids_df[id_col].astype(str).tolist()
id_to_index = {gid: i for i, gid in enumerate(ids)}

dmat = np.load(matrix_file, mmap_mode="r")

if dmat.shape != (len(ids), len(ids)):
    raise ValueError("Mash matrix dimensions do not match genome IDs.")

if len(id_to_index) != len(ids):
    raise ValueError("Duplicate IDs in Mash matrix ID file.")

results = []
distance_records = []

designs = {
    "random": random_df,
    "lineage_aware": group_df
}

for design, assignments in designs.items():

    if assignments["genome_id"].nunique() != len(ids):
        raise ValueError(f"{design}: not all genomes are represented.")

    if set(assignments["genome_id"]) != set(ids):
        raise ValueError(f"{design}: genome IDs do not match Mash matrix.")

    assignments = assignments.copy()
    assignments["matrix_index"] = assignments["genome_id"].map(id_to_index)

    if assignments["matrix_index"].isna().any():
        raise ValueError(f"{design}: missing Mash matrix indices.")

    for repeat in sorted(assignments["repeat"].unique()):
        repeat_df = assignments[assignments["repeat"] == repeat]

        for fold in sorted(repeat_df["fold"].unique()):
            test = repeat_df[repeat_df["fold"] == fold]
            train = repeat_df[repeat_df["fold"] != fold]

            test_idx = test["matrix_index"].to_numpy(dtype=int)
            train_idx = train["matrix_index"].to_numpy(dtype=int)

            nearest = np.asarray(
                dmat[np.ix_(test_idx, train_idx)]
            ).min(axis=1)

            train_groups = set(train["cluster_id"])
            test_groups = set(test["cluster_id"])
            shared_groups = train_groups & test_groups

            shared_test = test["cluster_id"].isin(shared_groups).sum()

            row = {
                "design": design,
                "repeat": int(repeat),
                "fold": int(fold),
                "test_genomes": len(test),
                "train_genomes": len(train),
                "shared_lineages": len(shared_groups),
                "test_genomes_in_shared_lineages": int(shared_test),
                "pct_test_in_shared_lineages": (
                    100 * shared_test / len(test)
                ),
                "median_nearest_distance": np.median(nearest),
                "p25_nearest_distance": np.percentile(nearest, 25),
                "p75_nearest_distance": np.percentile(nearest, 75),
                "mean_nearest_distance": np.mean(nearest),
                "minimum_distance": np.min(nearest),
                "maximum_distance": np.max(nearest)
            }

            results.append(row)

            for gid, distance in zip(test["genome_id"], nearest):
                distance_records.append({
                    "design": design,
                    "repeat": int(repeat),
                    "fold": int(fold),
                    "genome_id": gid,
                    "nearest_training_mash_distance": float(distance)
                })

            print(
                f"{design:14s} repeat={repeat + 1} fold={fold}: "
                f"median={np.median(nearest):.5f}, "
                f"shared lineages={len(shared_groups)}, "
                f"shared-lineage test genomes={shared_test}/{len(test)}"
            )

summary = pd.DataFrame(results)
distances = pd.DataFrame(distance_records)

summary_file = fold_dir / "split_distance_comparison.csv"
distances_file = fold_dir / "split_nearest_distances.csv"

summary.to_csv(summary_file, index=False)
distances.to_csv(distances_file, index=False)

print("\nOVERALL DESIGN COMPARISON")

for design in designs:
    part = distances[distances["design"] == design]
    values = part["nearest_training_mash_distance"].to_numpy()

    print(f"\n{design.upper()}")
    print(f"Median: {np.median(values):.5f}")
    print(f"P25:    {np.percentile(values, 25):.5f}")
    print(f"P75:    {np.percentile(values, 75):.5f}")
    print(f"Mean:   {np.mean(values):.5f}")
    print(f"Min:    {np.min(values):.5f}")
    print(f"Max:    {np.max(values):.5f}")

print("\nLINEAGE OVERLAP SUMMARY")
print(
    summary.groupby("design")[
        ["shared_lineages", "pct_test_in_shared_lineages"]
    ].mean().round(2).to_string()
)

print("\nSAVED:")
print(summary_file)
print(distances_file)
