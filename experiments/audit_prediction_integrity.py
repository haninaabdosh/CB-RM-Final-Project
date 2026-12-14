from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "validation"
OUT.mkdir(parents=True, exist_ok=True)

prediction_path = ROOT / "results/model_experiments/predictions.csv.gz"
random_path = ROOT / "processed_data/folds/random_folds_repeated_preview.csv"
group_path = ROOT / "processed_data/folds/group_folds_repeated_preview.csv"

def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

# Load fold manifests
random = pd.read_csv(random_path, dtype={"genome_id": str})
group = pd.read_csv(group_path, dtype={"genome_id": str})

random["split"] = "Random"
group["split"] = "Lineage-aware"
folds = pd.concat([random, group], ignore_index=True)

# Load predictions
pred = pd.read_csv(prediction_path, dtype={"genome_id": str})

manifest_key = ["split", "repeat", "fold", "genome_id"]
condition_keys = [
    "feature_set", "model", "strategy",
    "susceptible_share", "split", "repeat"
]
prediction_key = condition_keys + ["fold", "genome_id"]

# Match predictions to the expected fold and label
matched = pred.merge(
    folds[manifest_key + ["label"]],
    on=manifest_key,
    how="left",
    indicator=True,
    validate="many_to_one"
)

unmatched = int((matched["_merge"] != "both").sum())

matched["expected_y"] = matched["label"].map({
    "Susceptible": 1,
    "Resistant": 0
})
matched["y_true"] = pd.to_numeric(matched["y_true"], errors="coerce")
wrong_labels = int(
    (matched["y_true"] != matched["expected_y"]).sum()
)

matched["y_prob"] = pd.to_numeric(matched["y_prob"], errors="coerce")
invalid_probabilities = int(
    (
        matched["y_prob"].isna()
        | ~matched["y_prob"].between(0, 1)
    ).sum()
)

duplicate_predictions = int(
    matched.duplicated(prediction_key).sum()
)

duplicate_manifest_assignments = int(
    folds.duplicated(manifest_key).sum()
)

multi_fold_genomes = int(
    (
        folds.groupby(["split", "repeat", "genome_id"])["fold"]
        .nunique() > 1
    ).sum()
)

# Check complete coverage for each condition/repeat
repeat_coverage = (
    matched.groupby(condition_keys)
    .agg(
        rows=("genome_id", "size"),
        unique_genomes=("genome_id", "nunique"),
        folds=("fold", "nunique")
    )
)

bad_repeat_coverage = int(
    (
        (repeat_coverage["rows"] != 4000)
        | (repeat_coverage["unique_genomes"] != 4000)
        | (repeat_coverage["folds"] != 3)
    ).sum()
)

# Check each condition/fold against the expected fold size
expected_sizes = (
    folds.groupby(["split", "repeat", "fold"])
    .size()
    .to_dict()
)

fold_groups = (
    matched.groupby(condition_keys + ["fold"])
    .agg(
        rows=("genome_id", "size"),
        unique_genomes=("genome_id", "nunique")
    )
)

bad_fold_coverage = 0
for key, row in fold_groups.iterrows():
    split, repeat, fold = key[-3:]
    expected = expected_sizes.get((split, repeat, fold))
    if (
        expected is None
        or row["rows"] != expected
        or row["unique_genomes"] != expected
    ):
        bad_fold_coverage += 1

checks = {
    "No duplicate fold-manifest assignments":
        duplicate_manifest_assignments == 0,
    "Each genome belongs to one fold per repeat":
        multi_fold_genomes == 0,
    "Every prediction matches its expected test fold":
        unmatched == 0,
    "Every true label matches the fold manifest":
        wrong_labels == 0,
    "All prediction probabilities are valid":
        invalid_probabilities == 0,
    "No duplicate condition/genome predictions":
        duplicate_predictions == 0,
    "All condition/repeat groups cover 4,000 genomes":
        bad_repeat_coverage == 0,
    "All condition/fold groups match expected fold sizes":
        bad_fold_coverage == 0,
}

files = [prediction_path, random_path, group_path]

report = {
    "audit_timestamp_utc": datetime.now(timezone.utc).isoformat(),
    "prediction_rows": int(len(pred)),
    "unique_prediction_genomes": int(pred["genome_id"].nunique()),
    "fold_manifest_rows": int(len(folds)),
    "unique_conditions": int(pred[condition_keys].drop_duplicates().shape[0]),
    "condition_repeat_groups": int(len(repeat_coverage)),
    "condition_fold_groups": int(len(fold_groups)),
    "unmatched_predictions": unmatched,
    "incorrect_true_labels": wrong_labels,
    "invalid_probabilities": invalid_probabilities,
    "duplicate_predictions": duplicate_predictions,
    "duplicate_manifest_assignments": duplicate_manifest_assignments,
    "genomes_assigned_to_multiple_folds": multi_fold_genomes,
    "condition_repeat_coverage_errors": bad_repeat_coverage,
    "condition_fold_coverage_errors": bad_fold_coverage,
    "checks": checks,
    "overall": "PASS" if all(checks.values()) else "FAIL",
    "input_files": {
        str(path.relative_to(ROOT)): {
            "size_bytes": path.stat().st_size,
            "sha256": sha256(path)
        }
        for path in files
    }
}

# Save machine-readable evidence
json_path = OUT / "prediction_integrity_audit.json"
json_path.write_text(json.dumps(report, indent=2) + "\n")

# Save readable evidence
lines = [
    "PREDICTION INTEGRITY AUDIT",
    "=" * 50,
    f"UTC timestamp: {report['audit_timestamp_utc']}",
    "",
    f"Prediction rows: {report['prediction_rows']:,}",
    f"Unique prediction genomes: {report['unique_prediction_genomes']:,}",
    f"Fold manifest rows: {report['fold_manifest_rows']:,}",
    f"Unique experimental conditions: {report['unique_conditions']:,}",
    f"Condition/repeat groups: {report['condition_repeat_groups']:,}",
    f"Condition/fold groups: {report['condition_fold_groups']:,}",
    "",
    "CHECK RESULTS",
    "-" * 50,
]
for name, passed in checks.items():
    lines.append(f"{'PASS' if passed else 'FAIL'} - {name}")

lines += [
    "",
    f"OVERALL RESULT: {report['overall']}",
    "",
    "INPUT FILE HASHES",
    "-" * 50,
]
for name, details in report["input_files"].items():
    lines.append(name)
    lines.append(f"  Size: {details['size_bytes']:,} bytes")
    lines.append(f"  SHA-256: {details['sha256']}")

txt_path = OUT / "prediction_integrity_audit.txt"
txt_path.write_text("\n".join(lines) + "\n")

print("\n".join(lines))
print("\nSaved:")
print(txt_path.relative_to(ROOT))
print(json_path.relative_to(ROOT))

if report["overall"] != "PASS":
    raise SystemExit("Audit failed. Review the report.")
