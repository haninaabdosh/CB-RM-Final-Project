# Score the experiment grid: tables, figures and the paired tests.
#
# Reads : processed_data/results/predictions.csv.gz   (from Najma)
#         src/metrics.py
# Writes: processed_data/results/fold_table.csv       one row per fold
#         processed_data/results/summary_table.csv    one row per condition, mean and sd
#         processed_data/results/pooled_table.csv     every genome counted, dropped folds too
#         processed_data/results/paired_tests.csv     significance tests
#         processed_data/figures/rq1_rq2_recall.png   recall against susceptible share
#         processed_data/figures/rq3_smote_vs_weighting.png
#         processed_data/figures/rq4_random_vs_lineage.png
#
# Two different tests, because the two questions have different structure:
#   strategy vs baseline  -> Wilcoxon signed-rank, PAIRED. Every strategy sees identical
#                            folds by design, so each fold gives a matched pair.
#   random vs lineage     -> Mann-Whitney U, UNPAIRED. The two split families contain
#                            different genomes in different folds, so there is nothing to
#                            pair; treating them as paired would be wrong.

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon, mannwhitneyu

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
import metrics as mt

# Settings
primary_metric = "recall"        # susceptible-class recall is the primary metric
alpha = 0.05

candidates = [os.environ.get("CB_BASE_DIR"), Path(__file__).resolve().parent]
base_dir = next((Path(c) for c in candidates if c and (Path(c) / "processed_data").exists()), None)
if base_dir is None:
    raise FileNotFoundError("Could not find processed_data. Set CB_BASE_DIR.")

processed_dir = base_dir / "processed_data"
results_dir = processed_dir / "results"
fig_dir = processed_dir / "figures"
results_dir.mkdir(parents=True, exist_ok=True)
fig_dir.mkdir(parents=True, exist_ok=True)

# ---- load and check ----------------------------------------------------------------------
preds = mt.read_predictions(results_dir / "predictions.csv.gz")
print(f"{len(preds):,} prediction rows | "
      f"{preds[mt.condition_cols].drop_duplicates().shape[0]} folds")

# Is every condition complete? done_chunks() only knows a condition is present, not
# finished, so a run that died mid-condition leaves it short and nothing downstream notices.
# Fold sizes legitimately differ between folds, because lineage folds hold out whole clusters
# and stratified folds differ by one when the cohort is not divisible by 5. What must NOT
# differ is the size of the SAME fold across conditions: fold (split, repeat, fold) always
# holds the same genomes, so every condition has to report the same count for it.
per_fold = preds.groupby(mt.condition_cols, sort=False).size().reset_index(name="n")
expected = per_fold.groupby(["split", "repeat", "fold"])["n"].transform("max")
short = per_fold[per_fold.n < expected].assign(expected=expected[per_fold.n < expected])
if len(short):
    print(f"\nWARNING: {len(short)} conditions are short of genomes, so the grid was written "
          f"only partly. Re-run those conditions. First few:")
    print(short.head(10).to_string(index=False))

# And every genome should be tested exactly once per (split, repeat) within a condition.
total = per_fold.groupby(mt.grid_cols + ["repeat"])["n"].sum()
if total.nunique() > 1:
    print(f"\nNOTE: cohort size per repeat ranges {total.min()} to {total.max()}; "
          f"expected one value.")

for col in ["feature_set", "model", "strategy", "susceptible_share", "split"]:
    print(f"  {col:<18} {sorted(preds[col].unique())}")

# ---- the three tables --------------------------------------------------------------------
folds = mt.fold_table(preds)
summary = mt.summary_table(folds)
pooled = mt.pooled_table(preds)

folds.to_csv(results_dir / "fold_table.csv", index=False)
summary.to_csv(results_dir / "summary_table.csv", index=False)
pooled.to_csv(results_dir / "pooled_table.csv", index=False)

dropped = int((~folds.eligible).sum())
print(f"\nfold_table {len(folds)} rows | {dropped} folds excluded from the averages "
      f"({'fewer than 10 susceptible' if not mt.require_both_classes else 'fewer than 10 of either class'})")
if dropped:
    print(folds.loc[~folds.eligible, ["split", "susceptible_share", "repeat", "fold",
                                      "n_susceptible", "n_resistant"]]
          .drop_duplicates().to_string(index=False))

# Fold averages against pooled: if these disagree, the excluded folds were the hard ones,
# and that disagreement is itself a result worth reporting.
cmp = (summary.set_index(mt.grid_cols)[f"{primary_metric}_mean"]
       .to_frame("fold_mean")
       .join(pooled.groupby(mt.grid_cols)[primary_metric].mean().to_frame("pooled")))
cmp["gap"] = cmp.fold_mean - cmp.pooled
print(f"\nfold mean minus pooled {primary_metric}: "
      f"median {cmp.gap.median():+.4f}, largest {cmp.gap.abs().max():.4f}")
if cmp.gap.abs().max() > 0.02:
    worst = cmp.gap.abs().idxmax()
    print(f"  biggest gap at {worst}: fold mean {cmp.loc[worst,'fold_mean']:.4f} vs "
          f"pooled {cmp.loc[worst,'pooled']:.4f}")
    print("  the excluded folds were harder than average, so report both numbers")

# ---- paired tests: each strategy against baseline ----------------------------------------
# Wilcoxon signed-rank on fold-level recall. Valid because every strategy was trained and
# tested on identical folds, so fold i under SMOTE pairs with fold i under baseline.
# Only eligible folds enter, and a pair is dropped if either side is NaN.
print("\nSTRATEGY vs BASELINE  (Wilcoxon signed-rank, paired on folds)")
fold_key = ["feature_set", "model", "susceptible_share", "split", "repeat", "fold"]
rows = []
ok = folds[folds.eligible]

for (fs, model, share, split), g in ok.groupby(
        ["feature_set", "model", "susceptible_share", "split"], sort=False):
    base = g[g.strategy == "baseline"].set_index(["repeat", "fold"])[primary_metric]
    for strategy in ["class_weighting", "smote"]:
        other = g[g.strategy == strategy].set_index(["repeat", "fold"])[primary_metric]
        pair = pd.concat([base.rename("baseline"), other.rename("strategy")], axis=1).dropna()
        if len(pair) < 6:        # too few pairs for the test to mean anything
            stat, p = np.nan, np.nan
        else:
            diff = pair.strategy - pair.baseline
            if np.allclose(diff, 0):
                stat, p = np.nan, 1.0          # identical everywhere
            else:
                stat, p = wilcoxon(pair.strategy, pair.baseline)
        rows.append({"comparison": f"{strategy} vs baseline", "feature_set": fs,
                     "model": model, "susceptible_share": share, "split": split,
                     "n_pairs": len(pair),
                     "median_baseline": pair.baseline.median() if len(pair) else np.nan,
                     "median_strategy": pair.strategy.median() if len(pair) else np.nan,
                     "median_difference": (pair.strategy - pair.baseline).median() if len(pair) else np.nan,
                     "statistic": stat, "p_value": p,
                     "significant": bool(p < alpha) if np.isfinite(p) else False,
                     "test": "wilcoxon_paired"})

# ---- unpaired test: random vs lineage-aware (RQ4) ----------------------------------------
# Mann-Whitney U, because the two split families hold different genomes in different folds.
print("RANDOM vs LINEAGE-AWARE  (Mann-Whitney U, unpaired)")
for (fs, model, strategy, share), g in ok.groupby(
        ["feature_set", "model", "strategy", "susceptible_share"], sort=False):
    a = g.loc[g.split == "random", primary_metric].dropna()
    b = g.loc[g.split == "lineage", primary_metric].dropna()
    if len(a) < 6 or len(b) < 6:
        stat, p = np.nan, np.nan
    else:
        stat, p = mannwhitneyu(a, b, alternative="two-sided")
    rows.append({"comparison": "random vs lineage", "feature_set": fs, "model": model,
                 "strategy": strategy, "susceptible_share": share, "split": "both",
                 "n_pairs": f"{len(a)} vs {len(b)}",
                 "median_baseline": a.median() if len(a) else np.nan,
                 "median_strategy": b.median() if len(b) else np.nan,
                 "median_difference": (b.median() - a.median()) if len(a) and len(b) else np.nan,
                 "statistic": stat, "p_value": p,
                 "significant": bool(p < alpha) if np.isfinite(p) else False,
                 "test": "mannwhitney_unpaired"})

tests = pd.DataFrame(rows)
tests.to_csv(results_dir / "paired_tests.csv", index=False)
n_sig = int(tests.significant.sum())
print(f"  {len(tests)} comparisons, {n_sig} significant at p < {alpha}")

# ---- figures -----------------------------------------------------------------------------
# One figure per research question. Everything is read off susceptible-class recall, with the
# susceptible share on the x axis reversed so the training data gets scarcer to the right.
strategy_colour = {"baseline": "#4c78a8", "class_weighting": "#e45756", "smote": "#59a14f"}
shares = sorted(summary.susceptible_share.unique(), reverse=True)

# RQ1 and RQ2: recall against susceptible share, per strategy. Panels are model x split.
combos = [(m, sp) for m in sorted(summary.model.unique()) for sp in ["random", "lineage"]]
fig, axes = plt.subplots(1, len(combos), figsize=(4.2 * len(combos), 3.8), sharey=True)
axes = np.atleast_1d(axes)
for ax, (model, split) in zip(axes, combos):
    for strategy, colour in strategy_colour.items():
        g = (summary[(summary.model == model) & (summary.split == split)
                     & (summary.strategy == strategy)]
             .set_index("susceptible_share").reindex(shares))
        ax.errorbar(range(len(shares)), g[f"{primary_metric}_mean"],
                    yerr=g[f"{primary_metric}_sd"], marker="o", capsize=3,
                    label=strategy, color=colour)
    ax.set_xticks(range(len(shares)))
    ax.set_xticklabels([f"{int(p*100)}%" for p in shares])
    ax.set_title(f"{model}\n{split} split", fontsize=10)
    ax.set_xlabel("susceptible share of training data")
axes[0].set_ylabel("susceptible-class recall")
axes[-1].legend(fontsize=8)
fig.suptitle("RQ1 and RQ2: susceptible detection as the class becomes rare")
plt.tight_layout(); plt.savefig(fig_dir / "rq1_rq2_recall.png", dpi=300); plt.close()

# RQ3: SMOTE minus class weighting. Above zero means SMOTE helped.
fig, ax = plt.subplots(figsize=(7, 3.8))
wide = summary.pivot_table(index=["feature_set", "model", "split", "susceptible_share"],
                           columns="strategy", values=f"{primary_metric}_mean")
if {"smote", "class_weighting"} <= set(wide.columns):
    d = (wide["smote"] - wide["class_weighting"]).reset_index()
    d.columns = list(d.columns[:-1]) + ["difference"]
    for (fs, model, split), g in d.groupby(["feature_set", "model", "split"]):
        g = g.set_index("susceptible_share").reindex(shares)
        ax.plot(range(len(shares)), g["difference"], marker="o",
                label=f"{fs} {model} {split}")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(range(len(shares)))
    ax.set_xticklabels([f"{int(p*100)}%" for p in shares])
    ax.set_xlabel("susceptible share of training data")
    ax.set_ylabel("recall: SMOTE minus class weighting")
    ax.legend(fontsize=7)
    ax.set_title("RQ3: does SMOTE beat class weighting?")
plt.tight_layout(); plt.savefig(fig_dir / "rq3_smote_vs_weighting.png", dpi=300); plt.close()

# RQ4: the random-versus-lineage gap, which is the generalisation penalty.
fig, ax = plt.subplots(figsize=(7, 3.8))
gap = summary.pivot_table(index=["feature_set", "model", "strategy", "susceptible_share"],
                          columns="split", values=f"{primary_metric}_mean")
if {"random", "lineage"} <= set(gap.columns):
    gap = (gap["random"] - gap["lineage"]).reset_index()
    gap.columns = list(gap.columns[:-1]) + ["gap"]
    for strategy, colour in strategy_colour.items():
        g = gap[gap.strategy == strategy].groupby("susceptible_share")["gap"].mean().reindex(shares)
        ax.plot(range(len(shares)), g, marker="o", label=strategy, color=colour)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(range(len(shares)))
    ax.set_xticklabels([f"{int(p*100)}%" for p in shares])
    ax.set_xlabel("susceptible share of training data")
    ax.set_ylabel("recall lost: random minus lineage")
    ax.legend(fontsize=8)
    ax.set_title("RQ4: how much recall is lost on unseen lineages?")
plt.tight_layout(); plt.savefig(fig_dir / "rq4_random_vs_lineage.png", dpi=300); plt.close()

# ---- headline numbers for the paper ------------------------------------------------------
print(f"\nHEADLINE: susceptible-class recall (mean of eligible folds)")
head = (summary.pivot_table(index=["model", "strategy"], columns=["split", "susceptible_share"],
                            values=f"{primary_metric}_mean")
        .reindex(columns=shares, level=1).round(3))
print(head.to_string())

print(f"\nsaved 4 tables to {results_dir}")
print(f"saved 3 figures to {fig_dir}")