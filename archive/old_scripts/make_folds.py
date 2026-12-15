# Build the cross-validation folds, check how far test genomes sit from training genomes, and
# work out the constant training size N.
#
# Reads : processed_data/clean_dataset.csv
#         processed_data/lineage/lineage_clusters.csv
#         processed_data/mash/mash_distance.npy, mash_ids.csv
# Writes: processed_data/folds/folds.csv          one row per genome per split per repeat
#         processed_data/folds/training_size.json N and the per-fold feasibility
#         processed_data/folds/nn_distance.csv    test-to-training distances per fold
#         processed_data/figures/nn_distance.png
#
# Two split families (proposal section 5.4.2):
#   random  = StratifiedKFold,           ignores lineage
#   lineage = StratifiedGroupKFold,      whole lineages held out, grouped on cluster_id
# 5 folds, 3 repeats, seed 100 + repeat. The same folds are used by every strategy, so the
# comparisons are fair.
#
# folds.csv gives the TEST fold of each genome. Its training set is every other genome with
# the same split and repeat. Najma's undersampling draws from that training set.

import json
import os
import sys
import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold

# Settings
n_splits = 5
n_repeats = 3
base_seed = 100                                   # the seed for repeat r is base_seed + r
susceptible_shares = [0.50, 0.20, 0.10, 0.05]     # target susceptible share of the TRAINING set
positive_label = "Susceptible"

candidates = [os.environ.get("CB_BASE_DIR"), Path(__file__).resolve().parent]
base_dir = next((Path(c) for c in candidates if c and (Path(c) / "processed_data").exists()), None)
if base_dir is None:
    raise FileNotFoundError("Could not find processed_data. Run data_cleaning.py first, or set CB_BASE_DIR.")

processed_dir = base_dir / "processed_data"
folds_dir = processed_dir / "folds"
fig_dir = processed_dir / "figures"
folds_dir.mkdir(parents=True, exist_ok=True)
fig_dir.mkdir(parents=True, exist_ok=True)

# ---- load --------------------------------------------------------------------------------
clusters = pd.read_csv(processed_dir / "lineage" / "lineage_clusters.csv",
                       dtype={"genome_id": str})
dmat = np.load(processed_dir / "mash" / "mash_distance.npy")
mash_ids = pd.read_csv(processed_dir / "mash" / "mash_ids.csv", dtype=str)["genome_id"].tolist()
assert dmat.shape == (len(mash_ids), len(mash_ids)), "distance matrix and id list do not match"

# Work in the distance matrix's order, so a genome's row index is also its index here.
clusters = clusters.set_index("genome_id").reindex(mash_ids).reset_index()
assert clusters["cluster_id"].notna().all(), "a genome in the matrix has no lineage cluster"

ids = clusters["genome_id"].to_numpy()
y = (clusters["label"] == positive_label).astype(int).to_numpy()   # 1 = susceptible
groups = clusters["cluster_id"].to_numpy()
n = len(ids)

print(f"{n} genomes | {int(y.sum())} susceptible ({100 * y.mean():.1f}%), "
      f"{int((1 - y).sum())} resistant | {len(np.unique(groups))} lineages")

# ---- build the folds ---------------------------------------------------------------------
rows = []           # one row per genome per split per repeat
fold_stats = []     # one row per (split, repeat, fold)

for split_name in ["random", "lineage"]:
    for repeat in range(n_repeats):
        seed = base_seed + repeat
        if split_name == "random":
            # shuffle=True is required for random_state to have any effect, so the three
            # repeats actually differ from each other.
            splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
            it = splitter.split(np.zeros(n), y)
        else:
            splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
            it = splitter.split(np.zeros(n), y, groups=groups)

        for fold, (train_idx, test_idx) in enumerate(it):
            for i in test_idx:
                rows.append((ids[i], split_name, repeat, fold,
                             clusters["label"].iat[i], int(groups[i])))

            n_s_tr = int(y[train_idx].sum())
            n_r_tr = int(len(train_idx) - n_s_tr)
            n_s_te = int(y[test_idx].sum())
            n_r_te = int(len(test_idx) - n_s_te)

            # No lineage may appear in both halves of a lineage-aware fold. This is the whole
            # point of that arm, so it is asserted rather than merely reported.
            if split_name == "lineage":
                overlap = set(groups[train_idx]) & set(groups[test_idx])
                assert not overlap, f"lineage leak in repeat {repeat} fold {fold}: {overlap}"

            # Largest training set reachable at each target share, given this fold's pool.
            # At share p the training set is p susceptible and (1-p) resistant, so it is
            # capped by whichever class runs out first.
            caps = {p: int(min(n_r_tr / (1 - p), n_s_tr / p)) for p in susceptible_shares}

            # How far is each test genome from its closest training genome? This is the
            # number section 5.4.2 promises, and it is what shows the lineage-aware split
            # really separates the data.
            nn = dmat[np.ix_(test_idx, train_idx)].min(axis=1)

            fold_stats.append({
                "split": split_name, "repeat": repeat, "fold": fold,
                "n_train": len(train_idx), "n_test": len(test_idx),
                "train_susceptible": n_s_tr, "train_resistant": n_r_tr,
                "test_susceptible": n_s_te, "test_resistant": n_r_te,
                "test_pct_susceptible": round(100 * n_s_te / len(test_idx), 1),
                "train_clusters": len(set(groups[train_idx])),
                "test_clusters": len(set(groups[test_idx])),
                "nn_median": float(np.median(nn)),
                "nn_p25": float(np.percentile(nn, 25)),
                "nn_p75": float(np.percentile(nn, 75)),
                "max_n_at_5pct": caps[0.05],
                "fold_cap": min(caps.values()),
                **{f"cap_{int(p*100)}pct": v for p, v in caps.items()},
            })

folds = pd.DataFrame(rows, columns=["genome_id", "split", "repeat", "fold", "label", "cluster_id"])
folds.to_csv(folds_dir / "folds.csv", index=False)

stats = pd.DataFrame(fold_stats)
stats.to_csv(folds_dir / "nn_distance.csv", index=False)

# Every genome must be tested exactly once per split per repeat.
counts = folds.groupby(["split", "repeat"])["genome_id"].nunique()
assert (counts == n).all(), f"not every genome is tested once per repeat:\n{counts}"
assert len(folds) == n * 2 * n_repeats, "unexpected number of rows in folds.csv"
print(f"folds.csv: {len(folds)} rows ({n} genomes x 2 splits x {n_repeats} repeats)")

# ---- the constant training size N --------------------------------------------------------
# N must be the same in every condition or the comparisons mean nothing, so it is the smallest
# cap across all 30 folds. Both arms are reported separately too, because if the lineage arm
# is the binding one that is a finding worth stating rather than hiding inside one number.
print("\nTRAINING SIZE FEASIBILITY")
print(f"{'arm':<10}{'min cap':>9}{'median':>9}{'max':>9}   binding share")
print("-" * 52)
per_arm = {}
for arm in ["random", "lineage"]:
    g = stats[stats.split == arm]
    binding = min(susceptible_shares, key=lambda p: g[f"cap_{int(p*100)}pct"].min())
    per_arm[arm] = int(g.fold_cap.min())
    print(f"{arm:<10}{g.fold_cap.min():>9}{int(g.fold_cap.median()):>9}{g.fold_cap.max():>9}"
          f"   {int(binding*100)}% susceptible")

n_global = int(stats.fold_cap.min())
print(f"\nconstant training size N = {n_global}")
for p in susceptible_shares:
    print(f"  {int(p*100):>2}% susceptible -> {round(p * n_global):>5} susceptible + "
          f"{n_global - round(p * n_global):>5} resistant")

# The 5% condition is where the study lives, so say plainly how thin it is.
n_sus_at_5 = round(0.05 * n_global)
print(f"\nthe 5% condition trains on {n_sus_at_5} susceptible genomes")
if n_sus_at_5 < 80:
    print("  WARNING: under about 80 the fold-to-fold noise is likely to swamp the difference")
    print("  between strategies, so RQ2 and RQ3 may come out inconclusive for lack of power.")

# Does every fold actually support the global N? It does by construction, but record it so
# Najma's undersampling can assert rather than assume.
stats["supports_global_n"] = stats.fold_cap >= n_global
assert stats["supports_global_n"].all(), "a fold cannot reach the global N"

json.dump({
    "n_training": n_global,
    "n_per_arm": per_arm,
    "susceptible_shares": susceptible_shares,
    "composition": {str(p): {"susceptible": round(p * n_global),
                             "resistant": n_global - round(p * n_global)}
                    for p in susceptible_shares},
    "n_splits": n_splits,
    "n_repeats": n_repeats,
    "base_seed": base_seed,
    "seeds": [base_seed + r for r in range(n_repeats)],
    "n_genomes": int(n),
    "n_susceptible": int(y.sum()),
    "n_resistant": int((1 - y).sum()),
    "n_clusters": int(len(np.unique(groups))),
    "fold_cap_min": int(stats.fold_cap.min()),
    "fold_cap_median": int(stats.fold_cap.median()),
    "created": dt.datetime.now().isoformat(timespec="seconds"),
}, open(folds_dir / "training_size.json", "w"), indent=2)

# ---- how far is test from training? ------------------------------------------------------
# If the lineage-aware split works, its test genomes sit measurably further from the training
# set than random-split test genomes do. That gap is the evidence for the whole design.
print("\nNEAREST-NEIGHBOUR MASH DISTANCE, test genome to closest training genome")
print(f"{'arm':<10}{'median':>10}{'p25':>10}{'p75':>10}")
print("-" * 40)
for arm in ["random", "lineage"]:
    g = stats[stats.split == arm]
    print(f"{arm:<10}{g.nn_median.median():>10.4f}{g.nn_p25.median():>10.4f}{g.nn_p75.median():>10.4f}")

rand_nn = stats.loc[stats.split == "random", "nn_median"].median()
lin_nn = stats.loc[stats.split == "lineage", "nn_median"].median()
print(f"\nlineage-aware test genomes sit {lin_nn / rand_nn:.1f}x further from training "
      f"than random-split ones" if rand_nn > 0 else "")
if lin_nn <= rand_nn:
    print("  WARNING: the lineage split is no further from training than the random split.")
    print("  The clustering threshold is probably too fine to separate real lineages.")

# ---- test-fold class balance -------------------------------------------------------------
print("\nTEST FOLD CLASS BALANCE (should stay near the cohort's natural share)")
for arm in ["random", "lineage"]:
    g = stats[stats.split == arm]
    print(f"  {arm:<9} {g.test_pct_susceptible.min():.1f}% to "
          f"{g.test_pct_susceptible.max():.1f}% susceptible "
          f"(cohort {100 * y.mean():.1f}%)")
thin = stats[stats.test_susceptible < 10]
if len(thin):
    print(f"\n  {len(thin)} folds have fewer than 10 susceptible test genomes and will be "
          f"excluded from the fold averages:")
    print(thin[["split", "repeat", "fold", "test_susceptible", "test_resistant"]].to_string(index=False))

# ---- figure ------------------------------------------------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
for arm, colour in [("random", "#4c78a8"), ("lineage", "#e45756")]:
    g = stats[stats.split == arm]
    ax[0].scatter(g.index, g.nn_median, label=arm, color=colour, s=28)
ax[0].set_ylabel("median distance to nearest\ntraining genome (Mash D)")
ax[0].set_xlabel("fold"); ax[0].legend(); ax[0].set_title("Test-to-training distance")

ax[1].boxplot([stats.loc[stats.split == "random", "nn_median"],
               stats.loc[stats.split == "lineage", "nn_median"]],
              tick_labels=["random", "lineage"])
ax[1].set_ylabel("median Mash D"); ax[1].set_title("Random vs lineage-aware")
plt.tight_layout(); plt.savefig(fig_dir / "nn_distance.png", dpi=300)

print(f"\nsaved folds.csv, training_size.json, nn_distance.csv to {folds_dir}")
print(f"saved nn_distance.png to {fig_dir}")
