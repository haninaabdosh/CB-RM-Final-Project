
import argparse
import csv
import gzip
import os
import time
import urllib.request
import urllib.error

MANIFEST = "processed_data/genome_ids_to_download_4000.csv"
METADATA = "processed_data/clean_dataset.csv"
OUTPUT_DIR = "raw_data/genomes"
SUCCESS_LOG = "results/download_logs/successful_genomes.txt"
FAILED_LOG = "results/download_logs/failed_genomes.txt"

BASE_URL = "https://www.bv-brc.org/api/genome_sequence/"
RECORD_LIMIT = 5000
RETRIES = 3


def load_expected_contigs():
    expected = {}

    with open(METADATA, newline="") as file:
        for row in csv.DictReader(file):
            genome_id = row["genome_id"].strip()
            expected[genome_id] = int(float(row["contigs"]))

    return expected


def validate_fasta(path, expected_contigs):
    count = 0

    with gzip.open(path, "rt") as handle:
        for line in handle:
            if line.startswith(">"):
                count += 1

    return count == expected_contigs and count > 0


def download_genome(genome_id, expected_contigs):
    output_file = os.path.join(OUTPUT_DIR, f"{genome_id}.fna.gz")
    temp_file = output_file + ".tmp"

    if os.path.exists(output_file):
        try:
            if validate_fasta(output_file, expected_contigs):
                return "skipped"
        except (OSError, EOFError, gzip.BadGzipFile):
            pass

    url = (
        BASE_URL
        + f"?eq(genome_id,{genome_id})"
        + "&http_accept=application%2Fdna%2Bfasta"
        + f"&limit({RECORD_LIMIT})"
    )

    for attempt in range(1, RETRIES + 1):
        try:
            request = urllib.request.Request(
                url,
                headers={"User-Agent": "CB-RM-Final-Project"}
            )

            with urllib.request.urlopen(request, timeout=300) as response:
                first_line = response.readline()

                if not first_line.startswith(b">"):
                    raise ValueError("Response is not valid FASTA")

                with gzip.open(temp_file, "wb") as compressed:
                    compressed.write(first_line)

                    while True:
                        chunk = response.read(1024 * 1024)
                        if not chunk:
                            break
                        compressed.write(chunk)

            if not validate_fasta(temp_file, expected_contigs):
                raise ValueError(
                    f"Expected {expected_contigs} contigs, "
                    "but downloaded FASTA has a different count"
                )

            os.replace(temp_file, output_file)
            return "downloaded"

        except Exception as error:
            if os.path.exists(temp_file):
                os.remove(temp_file)

            if attempt == RETRIES:
                return f"failed: {error}"

            time.sleep(3 * attempt)

    return "failed: unknown error"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ids", nargs="*", help="Specific genome IDs to test")
    parser.add_argument("--max-genomes", type=int, help="Limit number of genomes")
    args = parser.parse_args()

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs("results/download_logs", exist_ok=True)

    expected = load_expected_contigs()

    with open(MANIFEST, newline="") as file:
        genome_ids = [
            row["genome_id"].strip()
            for row in csv.DictReader(file)
        ]

    if args.ids:
        genome_ids = args.ids
    elif args.max_genomes:
        genome_ids = genome_ids[:args.max_genomes]

    downloaded = 0
    skipped = 0
    failed = []

    for index, genome_id in enumerate(genome_ids, start=1):
        if genome_id not in expected:
            result = "failed: missing metadata"
        else:
            result = download_genome(genome_id, expected[genome_id])

        if result == "downloaded":
            downloaded += 1
        elif result == "skipped":
            skipped += 1
        else:
            failed.append(genome_id)

        with open(SUCCESS_LOG, "a") as log:
            if result in ("downloaded", "skipped"):
                log.write(genome_id + "\n")

        with open(FAILED_LOG, "w") as log:
            log.write("\n".join(failed))

        print(
            f"[{index}/{len(genome_ids)}] {genome_id}: {result}",
            flush=True
        )

    print("\nDOWNLOAD SUMMARY")
    print("Total:", len(genome_ids))
    print("Downloaded:", downloaded)
    print("Skipped:", skipped)
    print("Failed:", len(failed))


if __name__ == "__main__":
    main()
