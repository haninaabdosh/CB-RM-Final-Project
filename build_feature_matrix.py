# Build Feature Set A: a binary genome x AMR-element matrix from the AMRFinderPlus output.
#
# Reads : results/amrfinder_full_4000/<genome_id>.tsv
#         processed_data/clean_dataset.csv        (to know which genomes we expect)
# Writes: processed_data/features/feature_set_a.csv    genome_id + one 0/1 column per element
#         processed_data/features/feature_set_a_summary.csv   prevalence of each element
#
# Only rows with Type == "AMR" are kept. That covers both acquired resistance genes
# (blaEC, sul1, aadA1 ...) and point mutations (gyrA_S83L, parC_S80I ...), which is exactly
# Feature Set A as described in the proposal. VIRULENCE and STRESS rows are dropped.
#
# The column vocabulary is collected across every annotated genome. That is unsupervised --
# it never looks at a label -- so it is not leakage, but say so in the report because a
# reader will ask.

import os
import sys
from pathlib import Path

import pandas as pd

# Settings
amr_dir_name = "amrfinder_full_4000"   # folder under results/ holding one .tsv per genome
keep_type = "AMR"

candidates = [os.environ.get("CB_BASE_DIR"), Path(__file__).resolve().parent]
base_dir = next((Path(c) for c in candidates if c and (Path(c) / "processed_data").exists()), None)
if base_dir is None:
    raise FileNotFoundError("Could not find processed_data. Set CB_BASE_DIR.")

processed_dir = base_dir / "processed_data"
amr_dir = base_dir / "results" / amr_dir_name
out_dir = processed_dir / "features"
out_dir.mkdir(parents=True, exist_ok=True)

clean = pd.read_csv(processed_dir / "clean_dataset.csv", dtype={"genome_id": str})
expected = set(clean["genome_id"])

tsv_files = sorted(amr_dir.glob("*.tsv"))
assert tsv_files, f"no AMRFinder output in {amr_dir}"
print(f"{len(tsv_files)} AMRFinder files in {amr_dir.name}")

# genome_id -> set of AMR element symbols found in it
found = {}
no_hits = []
unreadable = []

for path in tsv_files:
    genome_id = path.stem
    try:
        t = pd.read_csv(path, sep="\t", dtype=str)
    except Exception as error:
        unreadable.append((genome_id, str(error)))
        continue

    if "Type" not in t.columns or "Element symbol" not in t.columns:
        unreadable.append((genome_id, "unexpected columns"))
        continue

    amr = t[t["Type"] == keep_type]
    found[genome_id] = set(amr["Element symbol"].dropna())
    if not found[genome_id]:
        # A genome with no AMR element at all is possible and becomes an all-zero row.
        no_hits.append(genome_id)

print(f"parsed {len(found)} | {len(no_hits)} with no AMR element | {len(unreadable)} unreadable")
if unreadable:
    print("  unreadable:", unreadable[:5])

# The column vocabulary: every element symbol seen anywhere, sorted so the matrix is stable
# between runs.
elements = sorted({e for s in found.values() for e in s})
assert elements, "no AMR elements found in any file"
print(f"{len(elements)} distinct AMR elements")

# Build the matrix. Rows are in clean_dataset order so it lines up with everything else.
genome_ids = [g for g in clean["genome_id"] if g in found]
rows = []
for genome_id in genome_ids:
    present = found[genome_id]
    rows.append([1 if e in present else 0 for e in elements])

matrix = pd.DataFrame(rows, columns=elements)
matrix.insert(0, "genome_id", genome_ids)
matrix.to_csv(out_dir / "feature_set_a.csv", index=False)

# Which genomes in the cohort are still missing an annotation?
missing = expected - set(genome_ids)
extra = set(found) - expected
print(f"\nmatrix: {matrix.shape[0]} genomes x {len(elements)} features")
print(f"cohort genomes still unannotated: {len(missing)}")
if extra:
    print(f"annotated genomes not in the cohort (ignored): {len(extra)}")

# Prevalence, so you can see the matrix is sane before training on it.
prevalence = (matrix[elements].mean() * 100).sort_values(ascending=False)
summary = pd.DataFrame({"element": prevalence.index,
                        "n_genomes": matrix[elements].sum().reindex(prevalence.index).to_numpy(),
                        "pct_genomes": prevalence.round(2).to_numpy()})
summary.to_csv(out_dir / "feature_set_a_summary.csv", index=False)

print("\n15 most common elements:")
print(summary.head(15).to_string(index=False))

singletons = int((matrix[elements].sum() == 1).sum())
print(f"\nelements present in exactly one genome: {singletons}")
print(f"mean elements per genome: {matrix[elements].sum(axis=1).mean():.1f}")

# The quinolone-resistance mutations the proposal names explicitly. If these are absent the
# annotation has gone wrong, because ciprofloxacin resistance runs through them.
qrdr = [e for e in elements if e.startswith(("gyrA_", "parC_", "parE_", "gyrB_"))]
print(f"\nQRDR point mutations found ({len(qrdr)}): {qrdr[:12]}")
if not qrdr:
    print("  WARNING: no gyrA/parC mutations at all. Check the AMRFinder run.")

print(f"\nsaved feature_set_a.csv and feature_set_a_summary.csv to {out_dir}")