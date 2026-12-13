# Check that our Mash implementation is correct, on artificial genomes where the true answer
# is known. Real genomes are useless for this: we do not know how far apart they really are.
#
# Reads nothing, writes nothing. Run it before trusting the distance matrix.

import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
import mashlite as ml

k, s = ml.k_default, ml.s_default
rng = np.random.default_rng(42)         # fixed seed: the "random" genomes are the same every run
tmp = Path(tempfile.mkdtemp())
comp = {"A": "T", "C": "G", "G": "C", "T": "A"}


def write_fasta(path, seqs):
    # One contig per sequence: >contig0, >contig1, ...
    with open(path, "w") as fh:
        for i, sq in enumerate(seqs):
            fh.write(f">contig{i}\n{sq}\n")


def random_genome(n):
    return "".join(rng.choice(list("ACGT"), n))


def mutate(seq, p):
    # Replace each base with a DIFFERENT base with probability p, so the true distance is ~p.
    arr = np.array(list(seq))
    hit = rng.random(arr.size) < p
    for i in np.flatnonzero(hit):
        arr[i] = rng.choice([b for b in "ACGT" if b != arr[i]])
    return "".join(arr)


def revcomp(seq):
    # The other DNA strand: read backwards, swap A<->T and C<->G.
    return "".join(comp[b] for b in reversed(seq))


def dist_between(path_a, path_b):
    a, b = ml.sketch_genome(path_a, k, s), ml.sketch_genome(path_b, k, s)
    return ml.mash_distance(ml.jaccard(a, b, s), k)


# 400 kb of random DNA as two contigs, so contig handling is exercised too.
base = random_genome(400_000)
write_fasta(tmp / "base.fna", [base[:200_000], base[200_000:]])

# 1. A genome against an identical copy must give 0.
write_fasta(tmp / "same.fna", [base[:200_000], base[200_000:]])
d_same = dist_between(tmp / "base.fna", tmp / "same.fna")
print(f"identical genome      D = {d_same:.5f}")
assert d_same == 0.0

# 2. The same genome written from the other strand must also give 0. This is what canonical
#    k-mers are for: if they were broken, this would come out near 1.
write_fasta(tmp / "rc.fna", [revcomp(base[200_000:]), revcomp(base[:200_000])])
d_rc = dist_between(tmp / "base.fna", tmp / "rc.fna")
print(f"reverse complement    D = {d_rc:.5f}")
assert d_rc == 0.0

# 3. A run of 500 Ns: the k-mers touching them are skipped, so D should be tiny, not an error.
with_n = base[:100_000] + "N" * 500 + base[100_500:]
write_fasta(tmp / "withN.fna", [with_n[:200_000], with_n[200_000:]])
d_n = dist_between(tmp / "base.fna", tmp / "withN.fna")
print(f"run of 500 Ns         D = {d_n:.5f}   (small but not exactly 0 is correct)")
assert d_n < 0.001

# 4. Mutate at known rates: the estimated D should land close to the true rate. Three repeats
#    each, because a 1000-hash sketch is a random sample and the estimate wobbles.
print("\n true rate   mean D     min      max")
for p in [0.005, 0.01, 0.02, 0.05]:
    ests = []
    for _ in range(3):
        mut = mutate(base, p)           # mutate once, then split, or the halves differ
        write_fasta(tmp / "mut.fna", [mut[:200_000], mut[200_000:]])
        ests.append(dist_between(tmp / "base.fna", tmp / "mut.fna"))
    print(f"   {p:.3f}     {np.mean(ests):.4f}   {min(ests):.4f}   {max(ests):.4f}")
    assert abs(np.mean(ests) - p) < 0.25 * p, f"estimate is off at rate {p}"

print("\nall checks passed")