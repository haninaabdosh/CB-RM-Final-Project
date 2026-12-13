from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.sparse import lil_matrix
from sklearn.metrics import adjusted_rand_score

# Three independent partitions, each with three folds.
N_FOLDS = 3
SEEDS = [42, 123, 2026]
TIME_LIMIT = 120

base = Path(__file__).resolve().parent

input_file = base / "processed_data/lineage/lineage_clusters.csv"
output_file = base / "processed_data/folds/group_folds_repeated_preview.csv"

df = pd.read_csv(input_file, dtype={"genome_id": str})

required = {"genome_id", "cluster_id", "label"}
if not required.issubset(df.columns):
    raise ValueError(f"Missing columns: {required - set(df.columns)}")

if df["genome_id"].duplicated().any():
    raise ValueError("Duplicate genome IDs found.")

if not df["label"].isin(["Susceptible", "Resistant"]).all():
    raise ValueError("Unexpected or missing labels.")

groups = (
    df.groupby("cluster_id")
      .agg(
          susceptible=("label", lambda s: s.eq("Susceptible").sum()),
          resistant=("label", lambda s: s.eq("Resistant").sum()),
          size=("genome_id", "size")
      )
      .sort_values("size", ascending=False)
)

G = len(groups)
F = N_FOLDS
counts = groups[["susceptible", "resistant"]].to_numpy(dtype=float)
targets = counts.sum(axis=0) / F

nx = G * F
n_variables = nx + F * 2 * 2

def x_index(g, f):
    return g * F + f

def deviation_index(f, c, positive):
    return nx + (f * 2 + c) * 2 + (0 if positive else 1)

# Each lineage must be assigned to exactly one fold.
# Each fold/class count is balanced against its target.
n_constraints = G + F * 2
A = lil_matrix((n_constraints, n_variables), dtype=float)
lower = np.zeros(n_constraints)
upper = np.zeros(n_constraints)

for g in range(G):
    for f in range(F):
        A[g, x_index(g, f)] = 1
    lower[g] = 1
    upper[g] = 1

for f in range(F):
    for c in range(2):
        row = G + f * 2 + c

        for g in range(G):
            A[row, x_index(g, f)] = counts[g, c]

        A[row, deviation_index(f, c, True)] = -1
        A[row, deviation_index(f, c, False)] = 1

        lower[row] = targets[c]
        upper[row] = targets[c]

integrality = np.zeros(n_variables, dtype=int)
integrality[:nx] = 1

variable_lower = np.zeros(n_variables)
variable_upper = np.full(n_variables, np.inf)
variable_upper[:nx] = 1

all_assignments = []
all_summaries = []

for repeat, seed in enumerate(SEEDS):
    print(f"\n{'=' * 60}")
    print(f"REPEAT {repeat + 1} | seed={seed}")
    print("=" * 60)

    objective = np.zeros(n_variables)

    for f in range(F):
        for c in range(2):
            objective[deviation_index(f, c, True)] = 1.0 / targets[c]
            objective[deviation_index(f, c, False)] = 1.0 / targets[c]

    # Tiny seeded tie-breaker encourages different valid allocations.
    rng = np.random.default_rng(seed)
    objective[:nx] = rng.uniform(0, 1e-7, nx)

    result = milp(
        c=objective,
        integrality=integrality,
        bounds=Bounds(variable_lower, variable_upper),
        constraints=LinearConstraint(A.tocsr(), lower, upper),
        options={
            "time_limit": TIME_LIMIT,
            "mip_rel_gap": 0.001
        }
    )

    print("Solver:", result.message)

    if not result.success or result.x is None:
        raise RuntimeError(
            f"Repeat {repeat + 1} did not reach an optimal solution. "
            f"Stopping rather than accepting an uncertain partition."
        )

    matrix = result.x[:nx].reshape(G, F)

    if not np.allclose(matrix.sum(axis=1), 1, atol=1e-5):
        raise RuntimeError("A lineage was not assigned exactly once.")

    assignment = np.argmax(matrix, axis=1)

    group_assignment = pd.DataFrame({
        "cluster_id": groups.index,
        "fold": assignment
    })

    preview = df.merge(
        group_assignment,
        on="cluster_id",
        validate="many_to_one"
    )

    if preview.groupby("cluster_id")["fold"].nunique().max() != 1:
        raise RuntimeError("Lineage leakage detected.")

    if preview["genome_id"].nunique() != len(df):
        raise RuntimeError("Genome assignment is not unique.")

    preview["repeat"] = repeat
    all_assignments.append(preview)

    summary = (
        preview.groupby("fold")
        .agg(
            genomes=("genome_id", "size"),
            susceptible=("label", lambda s: s.eq("Susceptible").sum()),
            resistant=("label", lambda s: s.eq("Resistant").sum()),
            lineages=("cluster_id", "nunique")
        )
    )

    summary["susceptible_pct"] = (
        100 * summary["susceptible"] / summary["genomes"]
    ).round(2)

    summary["repeat"] = repeat
    all_summaries.append(summary.reset_index())

    print("\nFOLD BALANCE")
    print(summary.to_string())

# Check that the three partitions are genuinely different.
print("\n" + "=" * 60)
print("PARTITION DIFFERENCES")
print("=" * 60)

assignment_vectors = []

for result_df in all_assignments:
    ordered = result_df.sort_values("genome_id")
    assignment_vectors.append(ordered["fold"].to_numpy())

for i in range(len(SEEDS)):
    for j in range(i + 1, len(SEEDS)):
        ari = adjusted_rand_score(
            assignment_vectors[i],
            assignment_vectors[j]
        )
        print(f"Repeat {i + 1} vs {j + 1}: ARI = {ari:.4f}")

combined = pd.concat(all_assignments, ignore_index=True)

assert len(combined) == len(df) * len(SEEDS)
assert combined.groupby("repeat")["genome_id"].nunique().eq(len(df)).all()

output_file.parent.mkdir(parents=True, exist_ok=True)

combined[
    ["repeat", "genome_id", "label", "cluster_id", "fold"]
].to_csv(output_file, index=False)

summary_file = output_file.with_name(
    "group_folds_repeated_summary.csv"
)

pd.concat(all_summaries).to_csv(summary_file, index=False)

print("\nVALIDATION")
print("All three repeats contain every genome exactly once.")
print("All lineages remain intact within each repeat.")
print("All solver runs reached optimal solutions.")

print("\nSaved:")
print(output_file)
print(summary_file)
print("\nOriginal fold files were not modified.")
