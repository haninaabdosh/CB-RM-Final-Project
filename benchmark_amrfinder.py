import csv
import os
import subprocess
import time
from pathlib import Path

manifest = Path("processed_data/genome_ids_to_download_4000.csv")
genome_dir = Path("raw_data/genomes")
output_dir = Path("results/amrfinder_benchmark")

output_dir.mkdir(parents=True, exist_ok=True)

# Read the selected genome manifest.
with manifest.open(newline="") as f:
    reader = csv.DictReader(f)
    id_col = "genome_id" if "genome_id" in reader.fieldnames else reader.fieldnames[0]
    genome_ids = [row[id_col].strip() for row in reader if row[id_col].strip()]

if len(genome_ids) != 4000 or len(set(genome_ids)) != 4000:
    raise SystemExit("Manifest validation failed: expected 4,000 unique genomes.")

# Exclude the already-tested pilot and select 10 available assemblies.
selected = []
for genome_id in genome_ids:
    if genome_id == "562.98110":
        continue
    fasta = genome_dir / f"{genome_id}.fna.gz"
    if fasta.is_file():
        selected.append(genome_id)
    if len(selected) == 10:
        break

if len(selected) != 10:
    raise SystemExit("Could not find 10 available assemblies.")

print("Benchmark genomes:", ", ".join(selected), flush=True)

summary = []

for i, genome_id in enumerate(selected, 1):
    fasta = genome_dir / f"{genome_id}.fna.gz"
    final_output = output_dir / f"{genome_id}.tsv"
    temp_output = output_dir / f"{genome_id}.tsv.tmp"
    log_file = output_dir / f"{genome_id}.log"

    print(f"\n[{i}/10] Processing {genome_id}", flush=True)

    start = time.time()

    command = [
        "conda", "run", "-n", "amrfinder", "amrfinder",
        "--nucleotide", str(fasta),
        "--organism", "Escherichia",
        "--plus",
        "--threads", "4",
        "--output", str(temp_output),
        "--log", str(log_file)
    ]

    result = subprocess.run(command, capture_output=True, text=True)
    elapsed = time.time() - start

    valid = (
        result.returncode == 0
        and temp_output.is_file()
        and temp_output.stat().st_size > 0
    )

    annotation_count = 0

    if valid:
        with temp_output.open(newline="") as f:
            reader = csv.DictReader(f, delimiter="\t")
            valid = (
                reader.fieldnames is not None
                and "Element symbol" in reader.fieldnames
                and "Scope" in reader.fieldnames
            )
            if valid:
                annotation_count = sum(1 for _ in reader)

    if valid:
        os.replace(temp_output, final_output)
        status = "SUCCESS"
    else:
        temp_output.unlink(missing_ok=True)
        status = "FAILED"

    if result.stdout:
        print(result.stdout.strip(), flush=True)
    if result.stderr:
        print(result.stderr.strip(), flush=True)

    print(
        f"{status} | {elapsed:.1f} seconds | "
        f"{annotation_count} annotations",
        flush=True
    )

    summary.append({
        "genome_id": genome_id,
        "status": status,
        "seconds": round(elapsed, 2),
        "annotations": annotation_count,
        "return_code": result.returncode
    })

summary_path = output_dir / "benchmark_summary.csv"

with summary_path.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=summary[0].keys())
    writer.writeheader()
    writer.writerows(summary)

successful = [r for r in summary if r["status"] == "SUCCESS"]
failed = [r for r in summary if r["status"] == "FAILED"]

print("\n========== BENCHMARK SUMMARY ==========")
print("Successful:", len(successful))
print("Failed:", len(failed))

if successful:
    average = sum(r["seconds"] for r in successful) / len(successful)
    print(f"Average processing time: {average:.2f} seconds/genome")
    print(f"Estimated time for 4,000 genomes: {average * 4000 / 3600:.2f} hours")

print("Summary saved to:", summary_path)
