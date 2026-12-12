
import csv
import gzip
import os
import time
import urllib.request
import urllib.error

MANIFEST = "processed_data/genome_ids_to_download_4000.csv"
OUTPUT_DIR = "raw_data/genomes"
SUCCESS_LOG = "results/download_logs/successful_genomes.txt"
FAILED_LOG = "results/download_logs/failed_genomes.txt"

BASE_URL = "https://www.bv-brc.org/api/genome_sequence/"
RETRIES = 3
DELAY = 1
MAX_GENOMES = 4000

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs("results/download_logs", exist_ok=True)


def download_genome(genome_id):
    output_file = os.path.join(OUTPUT_DIR, f"{genome_id}.fna.gz")

    if os.path.exists(output_file) and os.path.getsize(output_file) > 0:
        try:
            with gzip.open(output_file, "rt") as handle:
                if handle.readline().startswith(">"):
                    return "skipped"
        except (OSError, EOFError):
            pass

    url = (
        BASE_URL
        + f"?eq(genome_id,{genome_id})"
        + "&http_accept=application%2Fdna%2Bfasta"
    )

    for attempt in range(1, RETRIES + 1):
        temp_file = output_file + ".tmp"

        try:
            request = urllib.request.Request(
                url,
                headers={"User-Agent": "CB-RM-Final-Project"}
            )

            with urllib.request.urlopen(request, timeout=180) as response:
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

            with gzip.open(temp_file, "rt") as check:
                if not check.readline().startswith(">"):
                    raise ValueError("Compressed FASTA validation failed")

            os.replace(temp_file, output_file)
            return "downloaded"

        except Exception as error:
            if os.path.exists(temp_file):
                os.remove(temp_file)

            if attempt == RETRIES:
                return f"failed: {error}"

            time.sleep(3 * attempt)

    return "failed: unknown error"


with open(MANIFEST, newline="") as file:
    genome_ids = [
        row["genome_id"].strip()
        for row in csv.DictReader(file)
    ]

genome_ids = genome_ids[:MAX_GENOMES]

downloaded = 0
skipped = 0
failed = []

for index, genome_id in enumerate(genome_ids, start=1):
    result = download_genome(genome_id)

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

    time.sleep(DELAY)

print("\nDOWNLOAD SUMMARY")
print("Total:", len(genome_ids))
print("Downloaded:", downloaded)
print("Skipped:", skipped)
print("Failed:", len(failed))
