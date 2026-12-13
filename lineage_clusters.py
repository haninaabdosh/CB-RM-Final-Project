# Turn the Mash distance matrix into lineage groups, so every genome gets a cluster_id and a
# whole lineage can be held out for testing.
#
# Reads : processed_data/mash/mash_distance.npy, mash_ids.csv
#         processed_data/clean_dataset.csv        (labels and sequence types)
# Writes: processed_data/lineage/lineage_clusters.csv   genome_id, cluster_id, st, label
#         processed_data/lineage/lineage_choice.json    the frozen threshold
#         processed_data/lineage/threshold_sweep.csv    every threshold tried
#         processed_data/figures/threshold_sweep.png
#
# Method (proposal section 3.2): genomes closer than a distance threshold are linked, and
# single-linkage clustering merges linked groups. Distances from Ondov et al. 2016,
# Genome Biology 17:132.
#
# The threshold is fixed BEFORE any modelling, by three structural rules:
#   1. no lineage may hold more than 20% of the genomes;
#   2. there must be at least min_clusters lineages, so 5 folds can be filled;
#   3. at most 20% of genomes may be singletons.
# Among the thresholds that pass all three, the COARSEST is chosen: it merges the most, so
# test lineages are the furthest from training ones, which is the conservative choice.
#
# Rule 3 exists because rules 1 and 2 alone can be satisfied by a degenerate clustering. On a
# chained distance matrix the only thresholds under the 20% cap are so fine that most genomes
# end up alone, and a split grouped on hundreds of singletons is a random split wearing a
# lineage-aware label, which would quietly destroy RQ4. It is a structural rule, so it keeps
# MLST out of the selection.
#
# Agreement with MLST is reported but NOT used to pick the threshold. Selecting on MLST
# agreement and then presenting that agreement as validation would be circular.
#
# If single linkage cannot satisfy the two rules, average linkage is the documented fallback.

import json
import os
import sys
import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")           # write figures to files, never open a window
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from sklearn.metrics import homogeneity_completeness_v_measure

# Settings
max_cluster_share = 0.20    # rule 1: largest lineage at most 20% of all genomes
min_clusters = 50           # rule 2: enough lineages to fill 5 folds
max_singleton_share = 0.20  # rule 3: at most 20% of genomes alone in their own lineage
n_thresholds = 40           # how many cut-offs to try

candidates = [os.environ.get("CB_BASE_DIR"), Path(__file__).resolve().parent]
base_dir = next((Path(c) for c in candidates if c and (Path(c) / "processed_data").exists()), None)
if base_dir is None:
    raise FileNotFoundError("Could not find processed_data. Run data_cleaning.py first, or set CB_BASE_DIR.")

processed_dir = base_dir / "processed_data"
mash_dir = processed_dir / "mash"
lineage_dir = processed_dir / "lineage"
fig_dir = processed_dir / "figures"
lineage_dir.mkdir(parents=True, exist_ok=True)
fig_dir.mkdir(parents=True, exist_ok=True)

# ---- load -------------------------------------------------------------------------------
dmat = np.load(mash_dir / "mash_distance.npy")
ids = pd.read_csv(mash_dir / "mash_ids.csv", dtype=str)["genome_id"].tolist()
assert dmat.shape == (len(ids), len(ids)), "distance matrix and id list do not match"

# clean_dataset.csv already holds a cleaned sequence type in the "st" column, with "", "-" and
# "None" turned into missing. Re-deriving it from the raw "mlst" string here would miss those,
# and the empty strings would be pooled into one fake sequence type.
clean = pd.read_csv(processed_dir / "clean_dataset.csv", dtype=str).drop_duplicates("genome_id")
data = clean.set_index("genome_id").reindex(ids)
missing_meta = int(data["label"].isna().sum())
assert missing_meta == 0, f"{missing_meta} genomes in the matrix are not in clean_dataset.csv"

# Sequence type as integers for the agreement measure; -1 marks unknown.
st_codes, _ = pd.factorize(data["st"])
known = st_codes >= 0
print(f"{len(ids)} genomes | sequence type known for {int(known.sum())} "
      f"({100 * known.mean():.1f}%)")

# ---- the threshold grid, taken from the real distances ----------------------------------
# A fixed grid can miss the range entirely. These percentiles cover where lineage structure
# actually sits: close pairs at the bottom, unrelated genomes at the top.
iu = np.triu_indices(len(ids), 1)                   # every pair once
pair_d = dmat[iu].astype(float)
lo, hi = np.percentile(pair_d, 0.01), np.percentile(pair_d, 50)
thresholds = np.unique(np.round(np.geomspace(max(lo, 1e-5), hi, n_thresholds), 6))
print(f"pairwise distances: median {np.median(pair_d):.4f}, "
      f"1st pct {np.percentile(pair_d, 1):.4f}, 99th pct {np.percentile(pair_d, 99):.4f}")
print(f"trying {len(thresholds)} thresholds from {thresholds[0]:.5f} to {thresholds[-1]:.5f}")
del pair_d

# scipy wants a condensed vector in float64. The matrix is float32 to save memory, so this is
# where the one unavoidable copy happens.
cond = squareform(dmat.astype(np.float64), checks=False)


def sweep(method, z):
    # Cut the tree at every threshold and record what the clustering looks like.
    rows = []
    for t in thresholds:
        lab = fcluster(z, t, criterion="distance")
        sizes = np.bincount(lab)[1:]                # cluster labels start at 1
        h, c, v = homogeneity_completeness_v_measure(st_codes[known], lab[known])
        rows.append(dict(method=method, threshold=t, n_clusters=len(sizes),
                         largest_share=sizes.max() / len(lab),
                         singletons=int((sizes == 1).sum()),
                         singleton_share=(sizes == 1).sum() / len(lab),
                         homogeneity=h, completeness=c, v_measure=v))
    return pd.DataFrame(rows)


def choose(sw):
    # The coarsest threshold that satisfies all three structural rules, or None.
    ok = sw[(sw.largest_share <= max_cluster_share)
            & (sw.n_clusters >= min_clusters)
            & (sw.singleton_share <= max_singleton_share)]
    return None if ok.empty else ok.sort_values("threshold").iloc[-1]


# ---- single linkage first, average only if it fails -------------------------------------
linkages = {}
linkages["single"] = linkage(cond, method="single")
sweeps = [sweep("single", linkages["single"])]
choice = choose(sweeps[0])

if choice is None:
    print("\nsingle linkage cannot satisfy the rules -> falling back to average linkage")
    linkages["average"] = linkage(cond, method="average")
    sweeps.append(sweep("average", linkages["average"]))
    choice = choose(sweeps[1])

del cond
sweep_df = pd.concat(sweeps, ignore_index=True)
sweep_df.to_csv(lineage_dir / "threshold_sweep.csv", index=False)
assert choice is not None, (
    "no threshold satisfies the three rules under either linkage. The distances are probably "
    "chained: every threshold either merges past the 20% cap or leaves most genomes alone. "
    "Widen the grid, or relax min_clusters / max_singleton_share and document it.")

method, threshold = choice["method"], float(choice["threshold"])

# ---- freeze the clustering ---------------------------------------------------------------
lab = fcluster(linkages[method], threshold, criterion="distance")
out = pd.DataFrame({"genome_id": ids, "cluster_id": lab,
                    "st": data["st"].to_numpy(), "label": data["label"].to_numpy()})
out["cluster_size"] = out.groupby("cluster_id")["genome_id"].transform("size")
out.to_csv(lineage_dir / "lineage_clusters.csv", index=False)

json.dump({"method": method, "threshold": threshold,
           "n_clusters": int(choice["n_clusters"]),
           "largest_share": float(choice["largest_share"]),
           "singletons": int(choice["singletons"]),
           "v_measure_vs_mlst": float(choice["v_measure"]),
           "homogeneity_vs_mlst": float(choice["homogeneity"]),
           "completeness_vs_mlst": float(choice["completeness"]),
           "singleton_share": float(choice["singleton_share"]),
           "rule_max_cluster_share": max_cluster_share,
           "rule_min_clusters": min_clusters,
           "rule_max_singleton_share": max_singleton_share,
           "selection": "coarsest threshold satisfying both rules; MLST not used to select",
           "n_genomes": len(ids),
           "created": dt.datetime.now().isoformat(timespec="seconds")},
          open(lineage_dir / "lineage_choice.json", "w"), indent=2)

print(f"\n{method} linkage, threshold {threshold:.5f}")
print(f"  {out.cluster_id.nunique()} lineages | "
      f"largest {100 * choice['largest_share']:.1f}% of genomes | "
      f"{int(choice['singletons'])} singletons "
      f"({100 * choice['singleton_share']:.1f}% of genomes)")
print(f"  agreement with MLST (reported, not used to select): "
      f"V-measure {choice['v_measure']:.3f}, homogeneity {choice['homogeneity']:.3f}, "
      f"completeness {choice['completeness']:.3f}")

# ---- the biggest lineages, for the report ------------------------------------------------
top = (out.groupby("cluster_id")
          .agg(n=("genome_id", "size"),
               pct_susceptible=("label", lambda s: round(100 * s.eq("Susceptible").mean(), 1)),
               main_st=("st", lambda s: s.mode().iat[0] if s.notna().any() else "unknown"))
          .sort_values("n", ascending=False))
print("\n10 largest lineages:")
print(top.head(10).to_string())

# ---- figure: how the threshold was chosen ------------------------------------------------
sw = sweep_df[sweep_df.method == method]
fig, ax = plt.subplots(1, 3, figsize=(15, 3.6), sharex=True)
ax[0].plot(sw.threshold, sw.n_clusters)
ax[0].axhline(min_clusters, color="red", ls="--", label=f"{min_clusters} minimum")
ax[0].set_ylabel("number of lineages"); ax[0].legend()
ax[1].plot(sw.threshold, sw.largest_share * 100)
ax[1].axhline(max_cluster_share * 100, color="red", ls="--", label="20% limit")
ax[1].set_ylabel("largest lineage (% of genomes)"); ax[1].legend()
ax[2].plot(sw.threshold, sw.v_measure)
ax[2].set_ylabel("agreement with MLST (V-measure)")
for a in ax:
    a.axvline(threshold, color="k", ls=":")
    a.set_xscale("log"); a.set_xlabel("Mash distance threshold")
fig.suptitle(f"{method} linkage; chosen threshold {threshold:.5f} (dotted)")
plt.tight_layout(); plt.savefig(fig_dir / "threshold_sweep.png", dpi=300)

print(f"\nsaved lineage_clusters.csv, lineage_choice.json, threshold_sweep.csv to {lineage_dir}")
print(f"saved threshold_sweep.png to {fig_dir}")