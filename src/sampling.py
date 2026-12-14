
"""Reproducible training-data sampling for ciprofloxacin experiments."""

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTEN


TRAINING_SIZE = 849

# Susceptible is the positive class (1).
# Resistant is the negative class (0).
SUSCEPTIBLE_COUNTS = {
    50: 424,
    20: 170,
    10: 85,
    5: 42,
}


def sample_training_data(
    X,
    y,
    genome_ids,
    susceptible_share,
    random_state=42,
):
    """Select a fixed-size training sample at the requested class ratio."""

    if susceptible_share not in SUSCEPTIBLE_COUNTS:
        raise ValueError(
            f"Unsupported susceptible share: {susceptible_share}"
        )

    X = np.asarray(X)
    y = np.asarray(y, dtype=int)
    genome_ids = np.asarray(genome_ids, dtype=str)

    if len(X) != len(y) or len(y) != len(genome_ids):
        raise ValueError("X, y, and genome_ids must have equal lengths.")

    if len(np.unique(genome_ids)) != len(genome_ids):
        raise ValueError("Duplicate genome IDs detected.")

    if not np.isin(y, [0, 1]).all():
        raise ValueError("Labels must be binary: 1=Susceptible, 0=Resistant.")

    if not np.isin(X, [0, 1]).all():
        raise ValueError("Features must contain only binary values (0/1).")

    n_susceptible = SUSCEPTIBLE_COUNTS[susceptible_share]
    n_resistant = TRAINING_SIZE - n_susceptible

    susceptible_idx = np.flatnonzero(y == 1)
    resistant_idx = np.flatnonzero(y == 0)

    if len(susceptible_idx) < n_susceptible:
        raise ValueError("Not enough susceptible genomes in training data.")

    if len(resistant_idx) < n_resistant:
        raise ValueError("Not enough resistant genomes in training data.")

    rng = np.random.default_rng(random_state)

    selected_susceptible = rng.choice(
        susceptible_idx,
        size=n_susceptible,
        replace=False,
    )

    selected_resistant = rng.choice(
        resistant_idx,
        size=n_resistant,
        replace=False,
    )

    selected_idx = np.concatenate(
        [selected_susceptible, selected_resistant]
    )

    rng.shuffle(selected_idx)

    X_sampled = X[selected_idx]
    y_sampled = y[selected_idx]
    ids_sampled = genome_ids[selected_idx]

    assert len(X_sampled) == TRAINING_SIZE
    assert (y_sampled == 1).sum() == n_susceptible
    assert (y_sampled == 0).sum() == n_resistant
    assert len(np.unique(ids_sampled)) == TRAINING_SIZE

    return X_sampled, y_sampled, ids_sampled


def calculate_class_weights(y):
    """Calculate balanced class weights from the sampled labels."""

    y = np.asarray(y, dtype=int)

    if not np.isin(y, [0, 1]).all():
        raise ValueError("Labels must be binary.")

    counts = np.bincount(y, minlength=2)

    if np.any(counts == 0):
        raise ValueError("Both classes must be present.")

    total = len(y)

    return {
        0: total / (2 * counts[0]),
        1: total / (2 * counts[1]),
    }


def apply_smoten(X, y, random_state=42):
    """Apply SMOTEN to training data only."""

    X = np.asarray(X)
    y = np.asarray(y, dtype=int)

    if not np.isin(X, [0, 1]).all():
        raise ValueError("SMOTEN input must contain binary features.")

    if not np.isin(y, [0, 1]).all():
        raise ValueError("Labels must be binary.")

    counts = np.bincount(y, minlength=2)

    if np.any(counts == 0):
        raise ValueError("Both classes are required for SMOTEN.")

    if np.min(counts) < 6:
        raise ValueError("At least 6 examples in each class are required.")

    sampler = SMOTEN(
        random_state=random_state,
        k_neighbors=5,
    )

    X_resampled, y_resampled = sampler.fit_resample(X, y)

    if not np.isin(X_resampled, [0, 1]).all():
        raise AssertionError("SMOTEN produced non-binary features.")

    return X_resampled, y_resampled
