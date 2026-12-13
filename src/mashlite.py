# Implemented using Mash definitiosn by (Ondov et al. 2016, Genome Biology 17:132).
#
# Workflow:
# FASTA --read_fasta--> contigs --contig_hashes--> hash of every k-mer --sketch_genome--> sketch --jaccard--> shared fraction --mash_distance--> D --distance_matrix--> all pairs
#
# This is a module, because distance_matrix can run in worker processes and on Windows a worker has to import the functions it runs.

import gzip
import math
import numpy as np

# k-mer length and sketch size: the Mash defaults
k_default = 21
s_default = 1000

# Added to every k-mer before scrambling. Value must be the same for every genome or a shared k-mer would hash differently in two sketches and never match
_seed_add = np.uint64(0x9E3779B97F4A7C15)

# One byte of FASTA text -> a small number. A -> 0, C -> 1, G -> 2, T -> 3 (either case),
# anything else (N, or an ambiguity code like R or Y) -> 4 meaning "bad base". 
# 256 entries, so converting a whole contig is one indexing operation instead of a Python loop over characters.
_lut = np.full(256, 4, dtype=np.uint8)
for _i, _b in enumerate(b"ACGT"):
    _lut[_b] = _i
for _i, _b in enumerate(b"acgt"):
    _lut[_b] = _i


def read_fasta(path):
    # Yield one contig at a time, as bytes. Plain or .gz both work.
    # A generator, so a 5 Mb genome is never held in memory all at once.
    path = str(path)
    opener = gzip.open if path.endswith(".gz") else open
    chunks = []
    with opener(path, "rb") as fh:          # raw bytes are faster than text
        for line in fh:
            if line.startswith(b">"):       # header line = previous contig is complete
                if chunks:
                    yield b"".join(chunks)
                    chunks = []
            else:
                chunks.append(line.strip())
        if chunks:                          # the last contig has no header after it
            yield b"".join(chunks)


def _mix(x):
    # Scramble 64-bit integers so they behave like random numbers
    # MinHash keeps the s smallest hashes, which is only a fair sample if the values are spreadevenly. 
    # Raw 2-bit k-mers are not: every k-mer starting with A would be small.
    # Mash uses MurmurHash3; this one applies to a whole array at once. Different values,
    # same statistical behaviour. The multiplications overflow on purpose and wrap around.
    x = x ^ (x >> np.uint64(30))
    x = x * np.uint64(0xBF58476D1CE4E5B9)
    x = x ^ (x >> np.uint64(27))
    x = x * np.uint64(0x94D049BB133111EB)
    x = x ^ (x >> np.uint64(31))
    return x


def contig_hashes(seq, k=k_default):
    # Hash every valid k-mer of one contig using canonical k-mers.
    # 2-bit encoding: 21 bases fit in 42 bits, so a k-mer is one integer. "ACG" = 0,1,2 = 000110.
    # Canonical: a k-mer and its reverse complement are the same DNA, so keep the smaller one
    # and it stops mattering which strand the assembler wrote.
    codes = _lut[np.frombuffer(seq, dtype=np.uint8)]

    n = codes.size - k + 1          # a sequence of length L has L - k + 1 windows
    if n <= 0:                      # contig shorter than k
        return np.empty(0, dtype=np.uint64)

    # Which windows contain no bad base? csum[i] counts bad bases in the first i positions, 
    # so the window starting at i has csum[i+k] - csum[i] of them. Avoids checking each window.
    bad = codes == 4
    csum = np.concatenate(([0], np.cumsum(bad, dtype=np.int64)))
    valid = (csum[k:] - csum[:-k]) == 0

    # Bad bases become 0 only to keep the arithmetic defined; those windows are dropped below.
    c = np.where(bad, 0, codes).astype(np.uint64)

    # Build every k-mer as one integer. Loop over the k positions (21 iterations), not over the
    # millions of windows. fw = forward strand, rc = reverse complement of the same window.
    fw = np.zeros(n, dtype=np.uint64)
    rc = np.zeros(n, dtype=np.uint64)
    for j in range(k):
        w = c[j:j + n]                          # base j of every window, as one array
        fw = (fw << np.uint64(2)) | w           # shift left, append base j at the bottom
        # In the reverse complement, base j is complemented (3 - w) and lands at position j
        # counted from the end, which is bit offset 2*j.
        rc |= (np.uint64(3) - w) << np.uint64(2 * j)

    canon = np.minimum(fw, rc)[valid]           # smaller of the two strands, valid windows only
    return _mix(canon + _seed_add)


def sketch_genome(path, k=k_default, s=s_default):
    # Bottom-s MinHash: the s smallest distinct hashes, sorted. Because _mix makes hashes look
    # random, those s are a random sample of the genome's k-mers, and every genome is sampled
    # by the same rule, so a shared k-mer gives the same number in both sketches.
    # k-mers never span two contigs, so each contig is hashed separately.
    parts = [contig_hashes(seq, k) for seq in read_fasta(path)]
    parts = [p for p in parts if p.size]
    if not parts:
        return np.empty(0, dtype=np.uint64)
    # np.unique sorts and drops duplicates (a repeated k-mer counts once).
    return np.unique(np.concatenate(parts))[:s]


def estimate_distinct_kmers(sketch, s=s_default):
    # Estimate the genome's distinct k-mer count from its sketch alone. If a genome has D
    # distinct k-mers spread evenly over 0..2^64, the s-th smallest sits about s/D of the way
    # along, so D is roughly s divided by that fraction. (s-1 makes it unbiased.)
    if sketch.size < s:                         # sketch holds every k-mer, so the count is exact
        return float(sketch.size)
    frac = float(sketch[s - 1]) / 2.0 ** 64
    return (s - 1) / frac


def jaccard(a, b, s=s_default):
    # Estimate the Jaccard index of two genomes from their sketches.
    # Merge the two sketches, keep the s smallest of the merged list (these are the s smallest
    # hashes of the UNION, so a random sample of it), then count how many appear in both.
    # Counting shared hashes directly would be biased, because a hash can be in both sketches
    # yet sit beyond the s smallest of the union.
    u, counts = np.unique(np.concatenate((a, b)), return_counts=True)
    u, counts = u[:s], counts[:s]
    if u.size == 0:
        return 0.0
    # Each sketch holds distinct values, so a count of 2 means "in both sketches".
    return float((counts == 2).sum()) / u.size


def mash_distance(j, k=k_default):
    # D = -(1/k) * ln( 2j / (1 + j) ), the Mash distance: an estimate of mutations per base.
    # Assume mutations hit each base at rate D. A k-mer survives with probability x = e^(-kD),
    # and two such genomes have Jaccard j = x / (2 - x). Solving for D gives the formula.
    if j <= 0:              # nothing shared; ln(0) undefined, so return the maximum
        return 1.0
    if j >= 1:              # everything shared
        return 0.0
    return min(1.0, -math.log(2 * j / (1 + j)) / k)


# Each worker process keeps the sketches here, filled once by _init_worker
# so the large list is not re-sent with every task.
_sk = None
_params = None


def _init_worker(sketches, k, s):
    global _sk, _params
    _sk, _params = sketches, (k, s)


def _row(i):
    # Distances from genome i to every genome after it: one row of the upper triangle.
    # The matrix is symmetric with a zero diagonal, so computing half of it is enough.
    k, s = _params
    return i, [mash_distance(jaccard(_sk[i], _sk[j], s), k) for j in range(i + 1, len(_sk))]


def distance_matrix(sketches, k=k_default, s=s_default, workers=1):
    # Square matrix of Mash distances. Entry [i, j] is the distance between genome i and j.
    # float32 because at 7,914 genomes float64 would be 500 MB; distances are 0..1 so the
    # precision is ample. Both triangles are filled in the loop, which avoids building a
    # second full-size matrix to mirror it.
    n = len(sketches)
    dmat = np.zeros((n, n), dtype=np.float32)
    if workers > 1:
        from multiprocessing import Pool
        with Pool(workers, initializer=_init_worker, initargs=(sketches, k, s)) as pool:
            # imap_unordered returns each row as soon as a worker finishes it; 
            # order does not matter because the row number comes back with the values.
            for i, vals in pool.imap_unordered(_row, range(n), chunksize=4):
                dmat[i, i + 1:] = vals
                dmat[i + 1:, i] = vals
    else:
        _init_worker(sketches, k, s)          
        for i in range(n):
            _, vals = _row(i)
            dmat[i, i + 1:] = vals
            dmat[i + 1:, i] = vals
    return dmat