# Turn the per-genome sketches into the pairwise Mash distance matrix.
#
# Reads : processed_data/genome_ids_to_download.csv  (the cohort)
#         processed_data/mash/sketches/*.npy         (one sketch per genome)
# Writes: processed_data/mash/mash_distance.npy      (float32, n x n)
#         processed_data/mash/mash_ids.csv           (which genome is which row)

import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
import mashlite as ml

# Settings
manifest_name = "genome_ids_to_download_4000.csv"   # swap this to change the cohort
k, s = ml.k_default, ml.s_default
workers = 4                      # conservative setting for a 10-core, 24 GiB Mac

candidates = [os.environ.get("CB_BASE_DIR"), Path(__file__).resolve().parent]
base_dir = next((Path(c) for c in candidates if c and (Path(c) / "processed_data").exists()), None)
if base_dir is None:
    raise FileNotFoundError("Could not find processed_data. Run data_cleaning.py first, or set CB_BASE_DIR.")

processed_dir = base_dir / "processed_data"
ids_csv = processed_dir / manifest_name
out_dir = processed_dir / "mash"
sketch_dir = out_dir / "sketches"
out_dir.mkdir(parents=True, exist_ok=True)


def main():
    # Only sketches belonging to the cohort, so a leftover from an old run cannot slip in.
    ids_keep = set(pd.read_csv(ids_csv, dtype=str)["genome_id"].str.strip())
    sketch_files = [f for f in sorted(sketch_dir.glob("*.npy")) if f.stem in ids_keep]
    assert sketch_files, f"no sketch in {sketch_dir} matches {ids_csv.name}"

    # ids[i] names row i and column i of the matrix. This order is what mash_ids.csv records.
    ids = [f.stem for f in sketch_files]
    sketches = [np.load(f) for f in sketch_files]

    # An empty sketch cannot be compared with anything.
    keep = [i for i, sk in enumerate(sketches) if sk.size > 0]
    ids = [ids[i] for i in keep]
    sketches = [sketches[i] for i in keep]
    missing = len(ids_keep) - len(ids)
    print(f"{len(ids)} genomes with a usable sketch | {missing} of the cohort still missing one")

    if missing != 0 or len(ids) != len(ids_keep):
        raise RuntimeError(
            f"Expected {len(ids_keep)} usable sketches, but found {len(ids)}. "
            "Resolve missing or unusable sketches before building the matrix."
        )

    # A sketch shorter than s means the genome had fewer than s distinct k-mers, so the file
    # was nearly empty or truncated.
    sizes = np.array([sk.size for sk in sketches])
    short = np.flatnonzero(sizes < s)
    print(f"all sketches hold s = {s} hashes: {not short.size}")
    if short.size:
        print("  short sketches:", [ids[i] for i in short])

    # The sketch gives an independent estimate of the genome's
    # distinct k-mer count, which is compared against the length BV-BRC reported in
    # clean_dataset.csv. A fixed window would not work, because the cohort spans 3-8 Mb; a
    # ratio does, because distinct 21-mers run at about 0.97 of genome length for E. coli.
    # A truncated download shows up as a ratio far below 1, contamination as one above.
    est = np.array([ml.estimate_distinct_kmers(sk, s) for sk in sketches])
    reported = (pd.read_csv(processed_dir / "clean_dataset.csv",
                            dtype={"genome_id": str}, usecols=["genome_id", "genome_length"])
                .set_index("genome_id")["genome_length"].reindex(ids).to_numpy(dtype=float))
    ratio = est / reported
    ok = np.isfinite(ratio)
    print(f"distinct k-mers vs reported genome length: median ratio {np.median(ratio[ok]):.2f} "
          f"(expect about 0.97)")
    odd = np.flatnonzero(ok & ((ratio < 0.8) | (ratio > 1.1)))
    if odd.size:
        print(f"  {odd.size} genomes look truncated or contaminated:")
        for i in odd[:10]:
            print(f"    {ids[i]}: {est[i]/1e6:.2f}M k-mers vs {reported[i]/1e6:.2f}Mb reported "
                  f"(ratio {ratio[i]:.2f})")
    if (~ok).sum():
        print(f"  {(~ok).sum()} genomes have no reported length in clean_dataset.csv")

    # The pairwise loop.
    t0 = time.time()
    dmat = ml.distance_matrix(sketches, k, s, workers=workers)
    print(f"\ndistance matrix {dmat.shape} in {time.time() - t0:.1f} s "
          f"({dmat.nbytes / 1e6:.0f} MB, {workers} worker(s))")

    # It must behave like a distance matrix.
    off = ~np.eye(len(ids), dtype=bool)          # everything except a genome against itself
    assert np.allclose(dmat, dmat.T), "matrix is not symmetric"
    assert np.allclose(np.diag(dmat), 0), "diagonal is not zero"
    print(f"between different genomes: min {dmat[off].min():.4f}, "
          f"mean {dmat[off].mean():.4f}, max {dmat[off].max():.4f}")
    # Each pair sits in the matrix twice, hence the halving.
    print("pairs at distance 1.0 (nothing shared):", int(((dmat == 1.0) & off).sum() // 2))

    np.save(out_dir / "mash_distance.npy", dmat)
    pd.Series(ids, name="genome_id").to_csv(out_dir / "mash_ids.csv", index=False)
    print(f"\nsaved mash_distance.npy and mash_ids.csv to {out_dir}")


# Windows needs this guard: without it every worker process re-runs the whole script.
if __name__ == "__main__":
    main()