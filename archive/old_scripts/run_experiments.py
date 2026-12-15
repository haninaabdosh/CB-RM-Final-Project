# Run the full experiment grid and write predictions.csv.gz.
#
# Reads : processed_data/features/feature_set_a.csv
#         processed_data/folds/group_folds_repeated_preview.csv    (lineage-aware folds)
#         processed_data/folds/random_folds_repeated_preview.csv   (random folds)
#         processed_data/clean_dataset.csv
#         src/metrics.py
# Writes: processed_data/results/predictions.csv.gz   (appended one condition at a time)
#         processed_data/folds/training_size.json     (a record of N and its composition)
#
# Grid: feature set x model x strategy x susceptible share x split x repeat x fold.
# Resumable: a condition already in the file is skipped, so an interrupted run carries on.
#
# For each fold:
#   1. take the training genomes (everything not in this test fold)
#   2. undersample them to exactly n_training genomes at the target susceptible share
#   3. apply the imbalance strategy
#   4. fit, predict probabilities on the untouched test fold, append
#
# Nothing is fitted on test data. The test fold keeps its natural class distribution.

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from imblearn.over_sampling import SMOTE

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
import metrics as mt

# Settings
feature_set = "A"
susceptible_shares = [0.50, 0.20, 0.10, 0.05]
base_seed = 100
models = ["logistic_regression", "random_forest"]
strategies = ["baseline", "class_weighting", "smote"]
splits = ["random", "lineage"]
positive_label = "Susceptible"

candidates = [os.environ.get("CB_BASE_DIR"), Path(__file__).resolve().parent]
base_dir = next((Path(c) for c in candidates if c and (Path(c) / "processed_data").exists()), None)
if base_dir is None:
    raise FileNotFoundError("Could not find processed_data. Set CB_BASE_DIR.")

processed_dir = base_dir / "processed_data"
results_dir = processed_dir / "results"
results_dir.mkdir(parents=True, exist_ok=True)
pred_path = results_dir / "predictions.csv.gz"

# ---- load ---------------------------------------------------------------------------------
features = pd.read_csv(processed_dir / "features" / "feature_set_a.csv",
                       dtype={"genome_id": str}).set_index("genome_id")
clean = pd.read_csv(processed_dir / "clean_dataset.csv", dtype={"genome_id": str})

# The two fold files use one row per genome per repeat and no "split" column, because each
# design lives in its own file. Join them into one table so the loop below can treat them
# the same way.
folds_dir = processed_dir / "folds"
parts = []
for name, split in [("group_folds_repeated_preview.csv", "lineage"),
                    ("random_folds_repeated_preview.csv", "random")]:
    part = pd.read_csv(folds_dir / name, dtype={"genome_id": str})
    part["split"] = split
    parts.append(part[["genome_id", "split", "repeat", "fold", "label", "cluster_id"]])
folds = pd.concat(parts, ignore_index=True)

# No lineage may sit in both halves of a lineage-aware fold. That is the whole point of the
# arm, so it is checked rather than assumed.
for (rep, fold), g in folds[folds.split == "lineage"].groupby(["repeat", "fold"]):
    same = folds[(folds.split == "lineage") & (folds.repeat == rep)]
    leak = set(g.cluster_id) & set(same.loc[same.fold != fold, "cluster_id"])
    assert not leak, f"lineage leak in repeat {rep} fold {fold}: {sorted(leak)[:5]}"

shares = susceptible_shares

# Only genomes that have BOTH a fold and a feature row can be used. If the annotation is
# still running, this is where the cohort shrinks, and it must be reported.
labels = clean.set_index("genome_id")["label"]
usable = sorted(set(features.index) & set(folds["genome_id"]))
folds = folds[folds["genome_id"].isin(usable)]
x_all = features.loc[usable]
y_all = (labels.reindex(usable) == positive_label).astype(int)

# The constant training size N: the largest training set every fold can supply at every
# target share. Computed from the folds actually in use, not assumed, so if the fold design
# changes N follows it.
fold_rows = []
for (split, repeat, fold), _ in folds.groupby(["split", "repeat", "fold"]):
    same = folds[(folds.split == split) & (folds.repeat == repeat)]
    train = same[same.fold != fold]
    n_s = int((train.label == positive_label).sum())
    n_r = len(train) - n_s
    fold_rows.append({"split": split, "repeat": repeat, "fold": fold,
                      "cap": min(int(min(n_r / (1 - p), n_s / p)) for p in shares)})
fold_caps = pd.DataFrame(fold_rows)
n_training = int(fold_caps.cap.min())

print(f"features : {features.shape[0]} genomes x {features.shape[1]} columns")
print(f"folds    : {folds['genome_id'].nunique()} genomes | "
      f"{folds['fold'].nunique()} folds x {folds['repeat'].nunique()} repeats x 2 splits")
print(f"usable   : {len(usable)} genomes "
      f"({int(y_all.sum())} susceptible, {int((1 - y_all).sum())} resistant)")
print(f"N        : {n_training} per training set")
for p in shares:
    print(f"           {int(p*100):>2}% susceptible -> {round(p*n_training):>4} susceptible + "
          f"{n_training - round(p*n_training):>4} resistant")

dropped = folds["genome_id"].nunique() - len(usable)
if dropped:
    print(f"WARNING: {dropped} genomes have a fold but no features and are excluded.")

# Record N alongside the folds so the report and Hanina's results step can cite it.
json.dump({
    "n_training": n_training,
    "n_per_arm": {s: int(fold_caps.loc[fold_caps.split == s, "cap"].min())
                  for s in sorted(fold_caps.split.unique())},
    "susceptible_shares": shares,
    "composition": {str(p): {"susceptible": round(p * n_training),
                             "resistant": n_training - round(p * n_training)}
                    for p in shares},
    "n_splits": int(folds["fold"].nunique()),
    "n_repeats": int(folds["repeat"].nunique()),
    "base_seed": base_seed,
    "seeds": [base_seed + r for r in range(folds["repeat"].nunique())],
    "n_genomes_with_features": len(usable),
    "n_susceptible": int(y_all.sum()),
    "n_resistant": int((1 - y_all).sum()),
}, open(folds_dir / "training_size.json", "w"), indent=2)


def undersample(train_ids, share, rng):
    # Draw exactly n_training genomes: share susceptible, the rest resistant.
    # Returns None when the fold cannot supply enough of either class.
    y_tr = y_all.loc[train_ids]
    sus = y_tr[y_tr == 1].index.to_numpy()
    res = y_tr[y_tr == 0].index.to_numpy()
    want_s = round(share * n_training)
    want_r = n_training - want_s
    if len(sus) < want_s or len(res) < want_r:
        return None
    return np.concatenate([rng.choice(sus, want_s, replace=False),
                           rng.choice(res, want_r, replace=False)])


def build_model(name, strategy, seed):
    # Hyperparameters are fixed by the proposal and never tuned.
    weight = "balanced" if strategy == "class_weighting" else None
    if name == "logistic_regression":
        # L2 is lbfgs's default penalty in every scikit-learn version, so it is left unset:
        # passing penalty="l2" explicitly is deprecated from 1.8 and warns on every fit.
        return LogisticRegression(C=1.0, solver="lbfgs", max_iter=2000,
                                  class_weight=weight, random_state=seed)
    return RandomForestClassifier(n_estimators=500, max_features="sqrt",
                                  class_weight=weight, random_state=seed, n_jobs=-1)


def susceptible_column(clf):
    # predict_proba columns follow clf.classes_, so find where class 1 actually sits
    # rather than assuming it is column 1.
    return int(np.where(clf.classes_ == 1)[0][0])


# ---- the grid -----------------------------------------------------------------------------
done = mt.done_chunks(pred_path)
print(f"\n{len(done)} conditions already done, resuming\n" if done else "\nstarting fresh\n")

total = len(models) * len(strategies) * len(shares) * len(splits) * folds["repeat"].nunique() * folds["fold"].nunique()
completed = 0
skipped_infeasible = []
t0 = time.time()

for model_name in models:
    for strategy in strategies:
        for share in shares:
            for split in splits:
                for repeat in sorted(folds["repeat"].unique()):
                    seed = base_seed + int(repeat)
                    for fold in sorted(folds["fold"].unique()):
                        key = (feature_set, model_name, strategy, share, split, int(repeat), int(fold))
                        completed += 1
                        if key in done:
                            continue

                        # folds.csv lists each genome's TEST fold, so training is everything
                        # else in the same split and repeat.
                        same = folds[(folds["split"] == split) & (folds["repeat"] == repeat)]
                        test_ids = same.loc[same["fold"] == fold, "genome_id"].to_numpy()
                        train_ids = same.loc[same["fold"] != fold, "genome_id"].to_numpy()

                        rng = np.random.default_rng(seed)
                        picked = undersample(train_ids, share, rng)
                        if picked is None:
                            skipped_infeasible.append(key)
                            continue

                        x_tr = x_all.loc[picked].to_numpy()
                        y_tr = y_all.loc[picked].to_numpy()
                        x_te = x_all.loc[test_ids].to_numpy()
                        y_te = y_all.loc[test_ids].to_numpy()

                        if strategy == "smote":
                            # SMOTE lifts the minority back to parity, inside the training
                            # fold only. k_neighbors must stay below the minority count.
                            n_min = int(min(np.bincount(y_tr, minlength=2)))
                            if n_min > 1:
                                k = min(5, n_min - 1)
                                x_tr, y_tr = SMOTE(random_state=seed, k_neighbors=k).fit_resample(x_tr, y_tr)

                        clf = build_model(model_name, strategy, seed)
                        clf.fit(x_tr, y_tr)
                        col = susceptible_column(clf)
                        y_prob = clf.predict_proba(x_te)[:, col]

                        mt.pred_chunk(pd.DataFrame({
                            "feature_set": feature_set, "model": model_name,
                            "strategy": strategy, "susceptible_share": share,
                            "split": split, "repeat": int(repeat), "fold": int(fold),
                            "genome_id": test_ids, "y_true": y_te, "y_prob": y_prob,
                        }), pred_path)

                        if completed % 25 == 0:
                            rate = completed / (time.time() - t0)
                            left = (total - completed) / rate / 60
                            print(f"[{completed}/{total}] {model_name} {strategy} "
                                  f"{int(share*100)}% {split} r{repeat}f{fold} "
                                  f"| about {left:.0f} min left", flush=True)

print(f"\ndone in {(time.time() - t0) / 60:.1f} min")
print(f"conditions written: {len(mt.done_chunks(pred_path))} of {total}")

if skipped_infeasible:
    print(f"\n{len(skipped_infeasible)} conditions could not be built -- a fold did not hold "
          f"enough of one class for N={n_training}:")
    bad = pd.DataFrame(skipped_infeasible, columns=mt.condition_cols)
    print(bad.groupby(["split", "susceptible_share"]).size().to_string())
    print("Lower n_training in training_size.json, or report these conditions as missing.")

print(f"\npredictions: {pred_path} "
      f"({pred_path.stat().st_size / 1e6:.1f} MB)" if pred_path.exists() else "no predictions written")
print("Next: python make_results.py")