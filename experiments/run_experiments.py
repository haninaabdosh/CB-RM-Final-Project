"""Run reproducible ciprofloxacin susceptibility experiments."""

import argparse
import json
import time
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from src.sampling import (
    sample_training_data,
    calculate_class_weights,
    apply_smoten,
)
from src.metrics import pred_chunk, done_chunks


FEATURE_FILES = {
    "AMR": "processed_data/features/amr_features.csv",
    "Quinolone": "processed_data/features/quinolone_features.csv",
    "All_annotations": "processed_data/features/all_annotation_features.csv",
}

FOLD_FILES = {
    "Random": "processed_data/folds/random_folds_repeated_preview.csv",
    "Lineage-aware": "processed_data/folds/group_folds_repeated_preview.csv",
}

FEATURE_SETS = list(FEATURE_FILES)
MODELS = ["LogisticRegression", "RandomForest"]
STRATEGIES = ["Baseline", "ClassWeighting", "SMOTEN"]
SHARES = [50, 20, 10, 5]

OUTPUT_DIR = Path("results/model_experiments")
PREDICTION_FILE = OUTPUT_DIR / "predictions.csv.gz"
CONFIG_FILE = OUTPUT_DIR / "run_config.json"


def load_features():
    matrices = {}

    reference_ids = None

    for name, path in FEATURE_FILES.items():
        df = pd.read_csv(path, dtype={"genome_id": str})

        if "genome_id" not in df.columns:
            raise ValueError(f"{name} has no genome_id column.")

        if df["genome_id"].duplicated().any():
            raise ValueError(f"{name} contains duplicate genome IDs.")

        indexed = df.set_index("genome_id")

        if not np.isin(indexed.to_numpy(), [0, 1]).all():
            raise ValueError(f"{name} contains non-binary features.")

        ids = indexed.index.tolist()

        if reference_ids is None:
            reference_ids = ids
        elif ids != reference_ids:
            raise ValueError(f"{name} genome IDs/order differ from AMR.")

        matrices[name] = indexed

        print(
            f"Loaded {name}: {len(indexed)} genomes, "
            f"{indexed.shape[1]} features"
        )

    return matrices


def load_folds():
    fold_tables = {}

    for split, path in FOLD_FILES.items():
        df = pd.read_csv(path, dtype={"genome_id": str})

        required = {"repeat", "genome_id", "label", "fold"}
        missing = required - set(df.columns)

        if missing:
            raise ValueError(f"{split} folds missing columns: {missing}")

        if df["genome_id"].duplicated().any():
            # Each genome occurs once per repeat, not once in the full file.
            duplicated = df.duplicated(["repeat", "genome_id"])
            if duplicated.any():
                raise ValueError(f"{split} has duplicate genome IDs per repeat.")

        if not set(df["label"].unique()).issubset(
            {"Susceptible", "Resistant"}
        ):
            raise ValueError(f"{split} has unexpected labels.")

        if set(df["repeat"].unique()) != {0, 1, 2}:
            raise ValueError(f"{split} must contain repeats 0, 1, 2.")

        for repeat in [0, 1, 2]:
            part = df[df["repeat"] == repeat]

            if part["genome_id"].nunique() != 4000:
                raise ValueError(f"{split}, repeat {repeat}: expected 4000 genomes.")

            if set(part["fold"].unique()) != {0, 1, 2}:
                raise ValueError(f"{split}, repeat {repeat}: expected folds 0, 1, 2.")

            appearances = part.groupby("genome_id")["fold"].nunique()

            if not (appearances == 1).all():
                raise ValueError(f"{split}, repeat {repeat}: invalid fold assignment.")

        fold_tables[split] = df

        print(f"Validated {split}: {len(df)} fold assignments")

    return fold_tables


def make_model(model_name, strategy, y_train, seed):
    class_weight = None

    if strategy == "ClassWeighting":
        class_weight = calculate_class_weights(y_train)

    if model_name == "LogisticRegression":
        return LogisticRegression(
            max_iter=2000,
            class_weight=class_weight,
            random_state=seed,
        )

    if model_name == "RandomForest":
        return RandomForestClassifier(
            n_estimators=200,
            class_weight=class_weight,
            random_state=seed,
            n_jobs=-1,
        )

    raise ValueError(f"Unknown model: {model_name}")


def run(max_fits=None):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    config = {
        "feature_sets": FEATURE_SETS,
        "models": MODELS,
        "strategies": STRATEGIES,
        "susceptible_shares": SHARES,
        "splits": list(FOLD_FILES),
        "repeats": 3,
        "folds": 3,
        "training_size": 849,
        "decision_threshold": 0.5,
        "logistic_regression_max_iter": 2000,
        "random_forest_estimators": 200,
        "smoten_k_neighbors": 5,
        "positive_class": "Susceptible",
    }

    if CONFIG_FILE.exists():
        previous = json.loads(CONFIG_FILE.read_text())

        if previous != config:
            raise RuntimeError(
                "Existing results use a different configuration. "
                "Do not mix experiment configurations in one output file."
            )
    else:
        CONFIG_FILE.write_text(json.dumps(config, indent=2) + "\n")

    matrices = load_features()
    fold_tables = load_folds()

    # The first feature set is used only to make the shared sampling decision.
    sampling_matrix = matrices["AMR"]

    completed = done_chunks(PREDICTION_FILE)
    print(f"\nAlready completed conditions: {len(completed)}")

    new_fits = 0
    start_all = time.perf_counter()

    for split in FOLD_FILES:
        folds = fold_tables[split]

        for repeat in [0, 1, 2]:
            repeat_df = folds[folds["repeat"] == repeat]

            for fold in [0, 1, 2]:
                test = repeat_df[repeat_df["fold"] == fold]
                train = repeat_df[repeat_df["fold"] != fold]

                train_ids = train["genome_id"].to_numpy(dtype=str)
                test_ids = test["genome_id"].to_numpy(dtype=str)

                train_y = train["label"].map({
                    "Susceptible": 1,
                    "Resistant": 0,
                }).to_numpy(dtype=int)

                test_y = test["label"].map({
                    "Susceptible": 1,
                    "Resistant": 0,
                }).to_numpy(dtype=int)

                if pd.isna(train_y).any() or pd.isna(test_y).any():
                    raise ValueError("Missing labels in fold data.")

                if set(train_ids) & set(test_ids):
                    raise ValueError("Training/test genome overlap detected.")

                if len(np.unique(train_ids)) != len(train_ids):
                    raise ValueError("Duplicate training genome IDs.")

                if len(np.unique(test_ids)) != len(test_ids):
                    raise ValueError("Duplicate test genome IDs.")

                if set(train_ids) | set(test_ids) != set(sampling_matrix.index):
                    raise ValueError("Fold genome IDs do not match feature matrices.")

                X_train_for_sampling = sampling_matrix.loc[
                    train_ids
                ].to_numpy()

                for share in SHARES:
                    seed = (
                        420000
                        + list(FOLD_FILES).index(split) * 10000
                        + repeat * 1000
                        + fold * 100
                        + share
                    )

                    _, y_sampled, sampled_ids = sample_training_data(
                        X_train_for_sampling,
                        train_y,
                        train_ids,
                        share,
                        random_state=seed,
                    )

                    sampled_ids = sampled_ids.astype(str)

                    if set(sampled_ids) & set(test_ids):
                        raise ValueError("Sampled training IDs overlap test IDs.")

                    for feature_name in FEATURE_SETS:
                        X_sampled = matrices[feature_name].loc[
                            sampled_ids
                        ].to_numpy()

                        if X_sampled.shape[0] != 849:
                            raise ValueError("Incorrect sampled training size.")

                        for model_name in MODELS:
                            for strategy in STRATEGIES:
                                key = (
                                    feature_name,
                                    model_name,
                                    strategy,
                                    share,
                                    split,
                                    repeat,
                                    fold,
                                )

                                if key in completed:
                                    continue

                                X_fit = X_sampled
                                y_fit = y_sampled

                                if strategy == "SMOTEN":
                                    X_fit, y_fit = apply_smoten(
                                        X_sampled,
                                        y_sampled,
                                        random_state=seed,
                                    )

                                model = make_model(
                                    model_name,
                                    strategy,
                                    y_fit,
                                    seed,
                                )

                                fit_start = time.perf_counter()
                                model.fit(X_fit, y_fit)

                                positive_index = list(model.classes_).index(1)
                                y_prob = model.predict_proba(
                                    matrices[feature_name].loc[
                                        test_ids
                                    ].to_numpy()
                                )[:, positive_index]

                                if not np.isfinite(y_prob).all():
                                    raise ValueError("Non-finite predicted probabilities.")

                                if not np.isin(y_prob, [0, 1]).all() and (
                                    (y_prob < 0).any() or (y_prob > 1).any()
                                ):
                                    raise ValueError("Predicted values outside [0, 1].")

                                chunk = pd.DataFrame({
                                    "feature_set": feature_name,
                                    "model": model_name,
                                    "strategy": strategy,
                                    "susceptible_share": share,
                                    "split": split,
                                    "repeat": repeat,
                                    "fold": fold,
                                    "genome_id": test_ids,
                                    "y_true": test_y,
                                    "y_prob": y_prob,
                                })

                                pred_chunk(chunk, PREDICTION_FILE)

                                completed.add(key)
                                new_fits += 1

                                elapsed = time.perf_counter() - fit_start

                                print(
                                    f"[{len(completed)}/1296] "
                                    f"{split} | repeat={repeat} fold={fold} | "
                                    f"{feature_name} | {model_name} | "
                                    f"{strategy} | {share}% | "
                                    f"{elapsed:.2f}s"
                                )

                                if max_fits is not None and new_fits >= max_fits:
                                    print("\nSmoke-test fit limit reached.")
                                    print(f"New fits this run: {new_fits}")
                                    return

    total_time = time.perf_counter() - start_all

    print("\n========== EXPERIMENT RUN COMPLETE ==========")
    print(f"Completed conditions: {len(completed)} / 1296")
    print(f"New fits this run: {new_fits}")
    print(f"Elapsed time: {total_time / 60:.2f} minutes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--max-fits",
        type=int,
        default=None,
        help="Stop after this many new model fits (for smoke testing).",
    )
    args = parser.parse_args()

    run(max_fits=args.max_fits)
