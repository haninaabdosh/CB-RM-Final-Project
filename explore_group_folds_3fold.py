from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.sparse import lil_matrix

# ------------------------------------------------------------
# Settings
# ------------------------------------------------------------
N_FOLDS = 3
SEED = 42
TIME_LIMIT = 120

base = Path(__file__).resolve().parent
input_file = base / "processed_data/lineage/lineage_clusters.csv"
output_file = base / "processed_data/folds/group_assignment_preview_3fold.csv"

df = pd.read_csv(input_file, dtype={"genome_id": str})

required = {"genome_id", "cluster_id", "label"}
if not required.issubset(df.columns):
    raise ValueError(f"Missing columns: {required - set(df.columns)}")

if df["genome_id"].duplicated().any():
    raise ValueError("Duplicate genome IDs found.")

if not df["label"].isin(["Susceptible", "Resistant"]).all():
    raise ValueError("Unexpected or missing susceptibility labels.")

# One row per lineage, with its two class counts.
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
C = 2

counts = groups[["susceptible", "resistant"]].to_numpy(dtype=float)
targets = counts.sum(axis=0) / F

print(f"Lineages: {G}")
print(f"Genomes: {int(counts.sum())}")
print(f"Target per fold: {targets[0]:.1f} susceptible, "
      f"{targets[1]:.1f} resistant")

# ------------------------------------------------------------
# MILP variables
#
# x[g,f] = 1 if lineage g is assigned to fold f.
# dp[f,c], dm[f,c] = positive/negative deviations from target.
# ------------------------------------------------------------
nx = G * F
nd = F * C * 2
n_variables = nx + nd

def x_index(g, f):
    return g * F + f

def deviation_index(f, c, positive):
    return nx + (f * C + c) * 2 + (0 if positive else 1)

n_constraints = G + F * C
A = lil_matrix((n_constraints, n_variables), dtype=float)
lower = np.zeros(n_constraints)
upper = np.zeros(n_constraints)

# Every lineage must be assigned to exactly one fold.
for g in range(G):
    for f in range(F):
        A[g, x_index(g, f)] = 1
    lower[g] = 1
    upper[g] = 1

# Balance susceptible and resistant counts around their targets.
for f in range(F):
    for c in range(C):
        row = G + f * C + c

        for g in range(G):
            A[row, x_index(g, f)] = counts[g, c]

        A[row, deviation_index(f, c, True)] = -1
        A[row, deviation_index(f, c, False)] = 1

        lower[row] = targets[c]
        upper[row] = targets[c]

# Minimize normalized absolute deviations.
objective = np.zeros(n_variables)

for f in range(F):
    for c in range(C):
        weight = 1.0 / targets[c]
        objective[deviation_index(f, c, True)] = weight
        objective[deviation_index(f, c, False)] = weight

# Tiny random tie-breaker so equivalent solutions can differ by seed.
rng = np.random.default_rng(SEED)
objective[:nx] = rng.uniform(0, 1e-7, nx)

integrality = np.zeros(n_variables, dtype=int)
integrality[:nx] = 1

variable_lower = np.zeros(n_variables)
variable_upper = np.full(n_variables, np.inf)
variable_upper[:nx] = 1

print("\nSolving group-allocation optimization...")
result = milp(
    c=objective,
    integrality=integrality,
    bounds=Bounds(variable_lower, variable_upper),
    constraints=LinearConstraint(A.tocsr(), lower, upper),
    options={"time_limit": TIME_LIMIT, "mip_rel_gap": 0.001}
)

if result.x is None:
    raise RuntimeError(
        f"No feasible assignment returned. Solver status: {result.message}"
    )

print("Solver status:", result.message)

# ------------------------------------------------------------
# Recover the assignment and validate it.
# ------------------------------------------------------------
assignment = np.argmax(
    result.x[:nx].reshape(G, F), axis=1
)

if not np.allclose(
    result.x[:nx].reshape(G, F).sum(axis=1), 1, atol=1e-5
):
    raise RuntimeError("Some lineages were not assigned exactly once.")

group_assignment = pd.DataFrame({
    "cluster_id": groups.index,
    "fold": assignment
})

preview = df.merge(group_assignment, on="cluster_id", validate="many_to_one")

# Every lineage must occur in exactly one fold.
assert preview.groupby("cluster_id")["fold"].nunique().max() == 1
assert preview["genome_id"].nunique() == len(df)

# ------------------------------------------------------------
# Report fold balance.
# ------------------------------------------------------------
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
).round(1)

print("\nCANDIDATE FOLD BALANCE")
print(summary.to_string())

print("\nDEVIATION FROM TARGET")
for col, target in [
    ("genomes", len(df) / F),
    ("susceptible", targets[0]),
    ("resistant", targets[1])
]:
    deviations = summary[col] - target
    print(
        f"{col}: target={target:.1f}, "
        f"min deviation={deviations.min():+.1f}, "
        f"max deviation={deviations.max():+.1f}"
    )

print("\nLINEAGE INTEGRITY: PASSED")
print("UNIQUE GENOME ASSIGNMENT: PASSED")

output_file.parent.mkdir(parents=True, exist_ok=True)
preview[["genome_id", "label", "cluster_id", "fold"]].to_csv(
    output_file, index=False
)

print("\nPreview saved to:", output_file)
print("Original fold files were not modified.")
