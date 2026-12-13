import argparse
import csv
import json
import os
import subprocess
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

MANIFEST = Path("processed_data/genome_ids_to_download_4000.csv")
GENOME_DIR = Path("raw_data/genomes")
DB = Path.home() / (
    "miniforge3/envs/amrfinder/share/amrfinderplus/data/2026-10-29.1"
)
AMRFINDER = "amrfinder"

SUMMARY_FIELDS = [
    "genome_id", "status", "seconds", "annotations",
    "return_code", "message"
]

write_lock = threading.Lock()


def read_manifest():
    with MANIFEST.open(newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or "genome_id" not in reader.fieldnames:
            raise SystemExit("Manifest must contain a genome_id column.")
        ids = [
            row["genome_id"].strip()
            for row in reader
            if row.get("genome_id", "").strip()
        ]

    if len(ids) != 4000 or len(set(ids)) != 4000:
        raise SystemExit(
            f"Manifest validation failed: {len(ids)} rows, "
            f"{len(set(ids))} unique IDs; expected 4,000."
        )
    return ids


def valid_tsv(path):
    if not path.is_file() or path.stat().st_size == 0:
        return False, 0

    try:
        with path.open(newline="") as f:
            reader = csv.DictReader(f, delimiter="\t")
            required = {"Element symbol", "Scope"}
            if not reader.fieldnames or not required.issubset(reader.fieldnames):
                return False, 0
            count = sum(1 for _ in reader)
        return True, count
    except (OSError, csv.Error):
        return False, 0


def save_summary(rows, path):
    # Write to a temporary file, then replace the previous checkpoint.
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(
        prefix="summary_", suffix=".tmp", dir=path.parent
    )
    os.close(fd)

    try:
        with open(temp_name, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        os.replace(temp_name, path)
    finally:
        if os.path.exists(temp_name):
            os.remove(temp_name)


def run_one(genome_id, output_dir, threads):
    fasta = GENOME_DIR / f"{genome_id}.fna.gz"
    final_tsv = output_dir / f"{genome_id}.tsv"
    temp_tsv = output_dir / f"{genome_id}.tsv.tmp"
    amr_log = output_dir / "logs" / f"{genome_id}.amrfinder.log"
    console_log = output_dir / "logs" / f"{genome_id}.console.log"

    start = time.perf_counter()
    command = [
        "conda", "run", "--no-capture-output", "-n", "amrfinder",
        AMRFINDER,
        "--nucleotide", str(fasta),
        "--organism", "Escherichia",
        "--database", str(DB),
        "--plus",
        "--threads", str(threads),
        "--output", str(temp_tsv),
        "--log", str(amr_log),
    ]

    return_code = -1
    message = ""

    try:
        with console_log.open("w") as log:
            result = subprocess.run(
                command,
                stdout=log,
                stderr=subprocess.STDOUT,
                text=True,
                check=False,
            )
        return_code = result.returncode

        is_valid, annotation_count = valid_tsv(temp_tsv)

        if return_code == 0 and is_valid:
            os.replace(temp_tsv, final_tsv)
            status = "SUCCESS"
        else:
            status = "FAILED"
            message = (
                "Invalid or missing TSV output"
                if return_code == 0
                else f"AMRFinder exited with code {return_code}"
            )
            temp_tsv.unlink(missing_ok=True)
            annotation_count = 0

    except Exception as exc:
        status = "FAILED"
        annotation_count = 0
        message = repr(exc)
        temp_tsv.unlink(missing_ok=True)

    elapsed = round(time.perf_counter() - start, 2)

    return {
        "genome_id": genome_id,
        "status": status,
        "seconds": elapsed,
        "annotations": annotation_count,
        "return_code": return_code,
        "message": message,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument(
        "--output-dir", type=Path,
        default=Path("results/amrfinder_pilot_20")
    )
    args = parser.parse_args()

    if args.limit < 1 or args.limit > 4000:
        raise SystemExit("--limit must be between 1 and 4000.")
    if args.workers < 1 or args.threads < 1:
        raise SystemExit("--workers and --threads must be positive.")

    if not DB.is_dir():
        raise SystemExit(f"Database directory not found: {DB}")

    ids = read_manifest()

    missing = [
        genome_id for genome_id in ids
        if not (GENOME_DIR / f"{genome_id}.fna.gz").is_file()
    ]
    if missing:
        raise SystemExit(
            f"{len(missing)} genome files are missing. "
            f"First missing IDs: {missing[:10]}"
        )

    selected = ids[:args.limit]
    output_dir = args.output_dir
    logs_dir = output_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    summary_path = output_dir / "summary.csv"
    metadata_path = output_dir / "run_metadata.json"

    previous = {}
    if summary_path.exists():
        with summary_path.open(newline="") as f:
            for row in csv.DictReader(f):
                previous[row["genome_id"]] = row

    # Only skip a previous success if its output still passes validation.
    completed = {}
    for genome_id in selected:
        old = previous.get(genome_id)
        tsv = output_dir / f"{genome_id}.tsv"
        is_valid, count = valid_tsv(tsv)

        if old and old["status"] == "SUCCESS" and is_valid:
            old["annotations"] = count
            completed[genome_id] = old

    pending = [g for g in selected if g not in completed]

    metadata = {
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "software": "AMRFinderPlus 4.2.7",
        "database": str(DB),
        "database_version": "2026-10-29.1",
        "database_format_version": "4.2.0",
        "organism": "Escherichia",
        "plus_mode": True,
        "manifest": str(MANIFEST),
        "requested_genomes": len(selected),
        "workers": args.workers,
        "threads_per_worker": args.threads,
        "output_directory": str(output_dir),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")

    print("========== AMRFINDER RUN ==========", flush=True)
    print(f"Manifest genomes: {len(ids)}", flush=True)
    print(f"Selected genomes: {len(selected)}", flush=True)
    print(f"Already completed: {len(completed)}", flush=True)
    print(f"To process: {len(pending)}", flush=True)
    print(f"Concurrent jobs: {args.workers}", flush=True)
    print(f"Threads per job: {args.threads}", flush=True)
    print(f"Output: {output_dir}", flush=True)

    rows = dict(completed)
    save_summary(
        [rows[g] for g in selected if g in rows],
        summary_path
    )

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(run_one, genome_id, output_dir, args.threads): genome_id
            for genome_id in pending
        }

        for future in as_completed(futures):
            genome_id = futures[future]
            try:
                result = future.result()
            except Exception as exc:
                result = {
                    "genome_id": genome_id,
                    "status": "FAILED",
                    "seconds": 0,
                    "annotations": 0,
                    "return_code": -1,
                    "message": repr(exc),
                }

            with write_lock:
                rows[genome_id] = result
                ordered_rows = [
                    rows[g] for g in selected if g in rows
                ]
                save_summary(ordered_rows, summary_path)

            print(
                f"{result['status']} | {genome_id} | "
                f"{result['seconds']} sec | "
                f"{result['annotations']} annotations",
                flush=True,
            )

    final_rows = [rows[g] for g in selected if g in rows]
    successful = [r for r in final_rows if r["status"] == "SUCCESS"]
    failed = [r for r in final_rows if r["status"] != "SUCCESS"]

    metadata["finished_utc"] = datetime.now(timezone.utc).isoformat()
    metadata["successful"] = len(successful)
    metadata["failed"] = len(failed)
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")

    print("\n========== FINAL SUMMARY ==========")
    print("Successful:", len(successful))
    print("Failed:", len(failed))
    print("Summary:", summary_path)
    print("Metadata:", metadata_path)

    if successful:
        average = sum(float(r["seconds"]) for r in successful) / len(successful)
        print(f"Average seconds/genome: {average:.2f}")

    if failed:
        print("Failed genome IDs:", ", ".join(r["genome_id"] for r in failed))


if __name__ == "__main__":
    main()
