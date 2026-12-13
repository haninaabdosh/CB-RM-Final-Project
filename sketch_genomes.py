# Sketch every downloaded genome: one .npy sketch per genome.
#
# Reads : 
# processed_data/genome_ids_to_download_4000.csv
# raw_data/genomes/<genome_id>.fna.gz (from download_genomes.py)
# Writes: processed_data/mash/sketches/<genome_id>.npy (1000 uint64 hashes)
# Resumable: 
# a genome whose sketch already exists is skipped, so an interrupted run just carries on

import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
import mashlite as ml

# Settings
manifest_name = "genome_ids_to_download_4000.csv"   
k, s = ml.k_default, ml.s_default

candidates = [os.environ.get("CB_BASE_DIR"), Path(__file__).resolve().parent]
base_dir = next((Path(c) for c in candidates if c and (Path(c) / "processed_data").exists()), None)
if base_dir is None:
    raise FileNotFoundError("Could not find processed_data. Run data_cleaning.py first, or set CB_BASE_DIR.")

processed_dir = base_dir / "processed_data"
manifest_csv = processed_dir / manifest_name
genome_dir = base_dir / "raw_data" / "genomes"
sketch_dir = processed_dir / "mash" / "sketches"
sketch_dir.mkdir(parents=True, exist_ok=True)

genome_ids = pd.read_csv(manifest_csv, dtype=str)["genome_id"].str.strip().tolist()
print(f"manifest: {manifest_csv.name} | {len(genome_ids)} genomes")
print(f"genomes : {genome_dir}")
print(f"sketches: {sketch_dir}\n")

sketched = 0
skipped = 0
missing = []   # genome on the manifest with no downloaded FASTA
empty = []     # FASTA that produced no usable k-mer at all
t0 = time.time()

for i, genome_id in enumerate(genome_ids, start=1):
    out_file = sketch_dir / f"{genome_id}.npy"

    if out_file.exists() and out_file.stat().st_size > 0:
        valid = False
        try:
            existing = np.load(out_file, allow_pickle=False)
            valid = (
                existing.ndim == 1
                and 0 < existing.size <= s
                and existing.dtype == np.uint64
                and (
                    existing.size < 2
                    or np.all(existing[1:] > existing[:-1])
                )
            )
        except (OSError, ValueError, EOFError):
            valid = False

        if valid:
            skipped += 1
            continue

        print(f"Invalid existing sketch; regenerating: {genome_id}")
        out_file.unlink()

    fasta = genome_dir / f"{genome_id}.fna.gz"
    if not fasta.exists():
        missing.append(genome_id)
        continue

    sketch = ml.sketch_genome(fasta, k, s)
    if sketch.size == 0:
        empty.append(genome_id)
        continue

    tmp_file = out_file.with_name(out_file.name + ".tmp")
    with open(tmp_file, "wb") as fh:
        np.save(fh, sketch)
    os.replace(tmp_file, out_file)
    sketched += 1

    # Progress every 100 genomes, with an estimate of the time left.
    if sketched % 100 == 0:
        rate = sketched / (time.time() - t0)
        left = (len(genome_ids) - i) / rate / 60
        print(f"[{i}/{len(genome_ids)}] {sketched} sketched, "
              f"{rate:.1f}/s, about {left:.0f} min left", flush=True)

print(f"\nsketched {sketched} | already had {skipped} | "
      f"not downloaded {len(missing)} | unusable {len(empty)}")
print(f"took {(time.time() - t0) / 60:.1f} min")

if missing:
    print(f"\n{len(missing)} genomes on the manifest have no FASTA. Re-run download_genomes.py.")
    print("  first few:", missing[:10])
if empty:
    print(f"\n{len(empty)} FASTA files produced no k-mers (empty or corrupt download):")
    print("  ", empty[:10])

# checking
all_sketches = sorted(sketch_dir.glob("*.npy"))
print(f"\n{len(all_sketches)} sketches on disk")
if all_sketches:
    sizes = np.array([np.load(f).size for f in all_sketches])
    print(f"sketch length: min {sizes.min()}, median {int(np.median(sizes))}, max {sizes.max()} (expected {s})")
    short = int((sizes < s).sum())
    if short:
        print(f"  {short} sketches hold fewer than {s} hashes, so those genomes are very small or truncated")