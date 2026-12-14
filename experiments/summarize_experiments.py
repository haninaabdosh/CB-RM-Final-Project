"""Generate fold-level, repeat-level, and overall experiment summaries."""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.metrics import (
    read_predictions,
    fold_table,
    summary_table,
    pooled_table,
)

prediction_file = Path("results/model_experiments/predictions.csv.gz")
output_dir = Path("results/model_experiments")

if not prediction_file.exists():
    raise FileNotFoundError(prediction_file)

predictions = read_predictions(prediction_file)

expected_conditions = 1296
actual_conditions = predictions[
    [
        "feature_set",
        "model",
        "strategy",
        "susceptible_share",
        "split",
        "repeat",
        "fold",
    ]
].drop_duplicates().shape[0]

print("Prediction rows:", len(predictions))
print("Completed conditions:", actual_conditions, "/", expected_conditions)

folds = fold_table(predictions)
summary = summary_table(folds)
pooled = pooled_table(predictions)

folds.to_csv(output_dir / "fold_metrics.csv", index=False)
summary.to_csv(output_dir / "summary_metrics.csv", index=False)
pooled.to_csv(output_dir / "pooled_repeat_metrics.csv", index=False)

print("\nSaved:")
print("  fold_metrics.csv")
print("  summary_metrics.csv")
print("  pooled_repeat_metrics.csv")

if actual_conditions < expected_conditions:
    print("\nWARNING: Experiment is incomplete. Summaries are provisional.")
else:
    print("\nALL 1296 CONDITIONS ARE PRESENT.")
