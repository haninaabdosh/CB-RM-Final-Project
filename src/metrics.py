# Scoring for the ciprofloxacin class-imbalance experiments.
# Key points:
# Susceptible is the positive class (1). Resistant is the negative class (0).
# Susceptible-class recall is the primary metric.

import gzip
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

# Settings

decision_threshold = 0.5      # fixed by the proposal, never tuned

# A test fold enters the fold-level averages only if it is big enough in the relevant class.
# Its predictions are pooled, so no genome is ever lost.
min_fold_class_count = 10
require_both_classes = False
# require_both_classes = False -> exclude a fold with < 10 susceptible genomes
# require_both_classes = True  -> exclude a fold with < 10 of either class


# The columns that identify one experimental condition
condition_cols = ["feature_set", "model", "strategy", "susceptible_share", "split", "repeat", "fold"]
# The same, without repeat and fold: one row per condition in the summary tables.
grid_cols = ["feature_set", "model", "strategy", "susceptible_share", "split"]

pred_columns = condition_cols + ["genome_id", "y_true", "y_prob"]

# Scoring one set of predictions
def evaluate(y_true, y_prob, threshold=decision_threshold):
# Parameters
# y_true: 1 = susceptible, 0 = resistant; y_prob    : P(susceptible), float in 0..1.
# threshold : predict susceptible when y_prob >= threshold. Fixed at 0.5.
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob >= threshold).astype(int)

    # Confusion matrix
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())

    n_sus = tp + fn   # susceptible genomes in this test set
    n_res = tn + fp   # resistant genomes in this test set

    # recall
    recall = tp / n_sus if n_sus > 0 else np.nan
    # precision
    precision = tp / (tp + fp) if (tp + fp) > 0 else np.nan
    # specificity: the same idea as recall but for the resistant class.
    specificity = tn / n_res if n_res > 0 else np.nan

    # F1 is the harmonic mean of precision and recall. It is 0 (not undefined) when both are
    # defined but their sum is 0, because the model found nothing.
    if np.isnan(precision) or np.isnan(recall):
        f1 = np.nan
    elif (precision + recall) == 0:
        f1 = 0.0
    else:
        f1 = 2 * precision * recall / (precision + recall)

    # Balanced accuracy weights the two classes equally regardless of their sizes.
    if np.isnan(recall) or np.isnan(specificity):
        balanced_accuracy = np.nan
    else:
        balanced_accuracy = (recall + specificity) / 2

    # Average precision summarizes the precision-recall curve over all thresholds
    if n_sus > 0 and n_res > 0:
        average_precision = float(average_precision_score(y_true, y_prob))
    else:
        average_precision = np.nan

    # A model with no skill scores roughly the susceptible share of the test set on average precision, so this is the number to compare it against (Saito and Rehmsmeier 2015).
    no_skill = n_sus / (n_sus + n_res) if (n_sus + n_res) > 0 else np.nan

    return {"n": n_sus + n_res, "n_susceptible": n_sus, "n_resistant": n_res,
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "recall": recall, "precision": precision, "f1": f1,
            "specificity": specificity, "balanced_accuracy": balanced_accuracy,
            "average_precision": average_precision, "no_skill_ap": no_skill}


def fold_eligible(n_susceptible, n_resistant):
    if require_both_classes:
        return n_susceptible >= min_fold_class_count and n_resistant >= min_fold_class_count
    return n_susceptible >= min_fold_class_count


# Scoring the whole prediction table
def fold_table(preds):
    # Score every fold separately: one row per (condition, repeat, fold).
    check_predictions(preds)
    rows = []
    for key, g in preds.groupby(condition_cols, sort=False, dropna=False):
        row = dict(zip(condition_cols, key))        # the condition this fold belongs to
        row.update(evaluate(g["y_true"], g["y_prob"]))
        row["eligible"] = fold_eligible(row["n_susceptible"], row["n_resistant"])
        rows.append(row)
    return pd.DataFrame(rows)


def summary_table(folds, metrics=None):
    # Average the fold scores within each condition using eligible folds only.
    if metrics is None:
        metrics = ["recall", "precision", "f1", "balanced_accuracy", "average_precision"]

    rows = []
    for key, g in folds.groupby(grid_cols, sort=False, dropna=False):
        row = dict(zip(grid_cols, key))
        ok = g[g["eligible"]]                       # eligible folds only
        row["n_folds_total"] = len(g)
        row["n_folds_eligible"] = len(ok)
        row["n_folds_dropped"] = len(g) - len(ok)
        for m in metrics:
            row[m + "_mean"] = ok[m].mean() if len(ok) else np.nan
            row[m + "_sd"] = ok[m].std(ddof=1) if len(ok) > 1 else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def pooled_table(preds):
    # Score the pooled predictions, so folds dropped from the averages still count.
    # One row per (condition, repeat): each genome appears exactly once in each row.
    check_predictions(preds)
    by = grid_cols + ["repeat"]
    rows = []
    for key, g in preds.groupby(by, sort=False, dropna=False):
        row = dict(zip(by, key))
        row.update(evaluate(g["y_true"], g["y_prob"]))
        rows.append(row)
    return pd.DataFrame(rows)


def check_predictions(preds):
    # Fail if the prediction table is not in the agreed format.
    missing = [c for c in pred_columns if c not in preds.columns]
    assert not missing, f"prediction table is missing columns: {missing}"

    assert preds["y_prob"].dtype != bool, "y_prob is True/False: pass predict_proba, not predict"
    p = pd.to_numeric(preds["y_prob"], errors="coerce")
    assert p.notna().all(), "y_prob has values that are not numbers"
    assert p.between(0, 1).all(), "y_prob must be a probability in 0..1"

    # # All 0s and 1s means predict() was used instead of predict_proba()
    if len(p) >= 20:
        assert not set(pd.unique(p)) <= {0.0, 1.0}, \
            "y_prob is only 0s and 1s: pass predict_proba(X)[:, 1], not predict(X)"

# Writing and resuming the prediction file

def pred_chunk(df, path, check=True):
    path = Path(path)
    if check:
        check_predictions(df)

    missing = [c for c in pred_columns if c not in df.columns]
    assert not missing, f"chunk is missing columns: {missing}"
    chunk = df[pred_columns]
    n_conditions = chunk[condition_cols].drop_duplicates().shape[0]
    assert n_conditions == 1, f"pred_chunk expects one condition per call, got {n_conditions}"

    path.parent.mkdir(parents=True, exist_ok=True)
    first_write = not path.exists()
    with gzip.open(path, "at", newline="", encoding="utf-8") as fh:
        chunk.to_csv(fh, header=first_write, index=False)
    return len(chunk)


def done_chunks(path):
    path = Path(path)
    if not path.exists():
        return set()
    done = pd.read_csv(path, compression="gzip", usecols=condition_cols)
    return set(map(tuple, done[condition_cols].drop_duplicates().to_numpy()))


def read_predictions(path):
    # genome_id must stay text: 562.10 read as a float becomes 562.1, a different genome.
    preds = pd.read_csv(path, compression="gzip",
                        dtype={"genome_id": str, "feature_set": str, "model": str,
                               "strategy": str, "split": str})
    check_predictions(preds)
    return preds