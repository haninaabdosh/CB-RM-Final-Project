# The Effect of Class Imbalance on Machine Learning Prediction of Ciprofloxacin Susceptibility in Unseen *Escherichia coli* Lineages

Hanina and Najma — Research Methodology (COMP6696001) and Computational Biology (SCIE6062001)

Susceptible is the positive class. Susceptible-class recall is the primary metric.

## What the project does

Predicts ciprofloxacin susceptible vs resistant from *E. coli* genome features, while varying
two things at once:

- **class imbalance** — the training set is undersampled to 50, 20, 10 and 5% susceptible at a
  constant training size;
- **evaluation strictness** — a random split against a lineage-aware split where whole
  Mash-derived lineages are held out.

Models are Logistic Regression (L2, C=1, lbfgs) and Random Forest (500 trees, sqrt features),
with baseline, class weighting and SMOTE. Hyperparameters and the 0.5 decision threshold are
fixed and never tuned.

## Requirements

Python 3.11 or later.

```
pip install -r requirements.txt
```

`numpy`, `pandas`, `scipy`, `scikit-learn`, `imbalanced-learn`, `matplotlib`.

AMRFinderPlus must be installed separately for the annotation step. Its version and database
version are recorded in `results/amrfinder_environment.txt` and
`results/amrfinder_database_version.txt`.

## How to run

Each script reads and writes files only; run them in this order from the repository root.

```
python data_cleaning.py             # BV-BRC exports  -> clean_dataset.csv
python download_genomes.py          # genome manifest -> raw_data/genomes/*.fna.gz
python check_mash.py                # correctness check, needs no data
python sketch_genomes.py            # genomes -> MinHash sketches
python build_distance_matrix.py     # sketches -> mash_distance.npy
python lineage_clusters.py          # distances -> lineage_clusters.csv
python generate_repeated_group_folds.py    # lineage-aware folds
python generate_repeated_random_folds.py   # random folds
python compare_split_distances.py          # test-to-train distances for both designs
python benchmark_amrfinder.py       # AMRFinderPlus over the cohort
python build_feature_matrix.py      # AMRFinder output -> feature_set_a.csv
python run_experiments.py           # the grid -> predictions.csv.gz
python make_results.py              # tables, figures, significance tests
```

`download_genomes.py`, `sketch_genomes.py` and `run_experiments.py` are resumable: re-running
them skips work already on disk, so an interrupted run carries on.

## Checks worth watching

- `check_mash.py` must end with `all checks passed`. It estimates Mash distances between
  artificial genomes mutated at known rates, so the printed estimates should land within a few
  percent of 0.005, 0.01, 0.02 and 0.05.
- After downloading, average file size should be about 1.4 MB. The BV-BRC API returns only 25
  records per request unless given a limit, and one record is one contig, so a much smaller
  average means genomes arrived truncated.
- `build_distance_matrix.py` prints `distinct k-mers vs reported genome length: median ratio`.
  Expect about 0.97.
- `build_feature_matrix.py` reports which QRDR point mutations it found. No `gyrA` or `parC`
  mutations would mean the annotation went wrong.

## Layout

```
src/
  mashlite.py        our own MinHash and Mash distance (Ondov et al. 2016)
  metrics.py         scoring, fold averaging, pooling, the prediction-file format

data_cleaning.py              labels, metadata, quality filters, de-duplication
download_genomes.py           bulk FASTA download from BV-BRC
check_mash.py                 correctness of the Mash implementation
sketch_genomes.py             one sketch per genome
build_distance_matrix.py      all pairwise Mash distances
lineage_clusters.py           single-linkage lineages, threshold fixed before modelling
generate_repeated_group_folds.py    balanced lineage-aware folds, three partitions
generate_repeated_random_folds.py   matching random folds
explore_group_folds.py              fold composition checks
compare_split_distances.py          lineage overlap and test-to-train distances
benchmark_amrfinder.py        AMRFinderPlus runner
extract_amr_features.py       early two-genome feature test
build_feature_matrix.py       Feature Set A binary matrix
run_experiments.py            the full experiment grid
make_results.py               tables, figures, paired tests
make_folds.py                 earlier five-fold design, superseded

raw_data/          BV-BRC exports; genomes/ is gitignored
processed_data/    cleaning outputs, mash/, lineage/, folds/, features/, results/, figures/
results/           AMRFinderPlus output and download logs
```

Genome assemblies, sketches, the distance matrix and `predictions.csv.gz` are gitignored —
they are large and all reproducible from what is committed.

## Key settings

| setting | value | where |
|---|---|---|
| k-mer length, sketch size | 21, 1000 | `src/mashlite.py` |
| max lineage share, min lineages, max singletons | 20%, 50, 20% | `lineage_clusters.py` |
| folds, repeats, seeds | 3 x 3, seed 100 + repeat | `generate_repeated_*_folds.py` |
| susceptible shares | 50, 20, 10, 5% | `run_experiments.py` |
| decision threshold | 0.5 | `src/metrics.py` |
| fold eligibility | at least 10 susceptible in test | `src/metrics.py` |

## Outputs

| file | contents |
|---|---|
| `processed_data/clean_dataset.csv` | the labelled cohort |
| `processed_data/lineage/lineage_clusters.csv` | `cluster_id` per genome |
| `processed_data/folds/group_folds_repeated_preview.csv` | lineage-aware folds, one row per genome per repeat |
| `processed_data/folds/random_folds_repeated_preview.csv` | random folds, same format |
| `processed_data/folds/training_size.json` | constant training size N and its composition |
| `processed_data/features/feature_set_a.csv` | binary genome x AMR element matrix |
| `processed_data/results/predictions.csv.gz` | one row per genome per condition |
| `processed_data/results/summary_table.csv` | mean and sd per condition |
| `processed_data/results/pooled_table.csv` | metrics over pooled predictions |
| `processed_data/results/paired_tests.csv` | Wilcoxon and Mann-Whitney results |
| `processed_data/figures/` | all report figures |

## Division of work

Hanina: data cleaning, the Mash implementation and its validation, lineage clustering,
the metrics module, results and figures.

Najma: genome download, AMRFinderPlus and Feature Set A, the repeated-fold design,
the training pipeline and the experiment grid.

## References

1. Ondov BD, Treangen TJ, Melsted P, et al. Mash: fast genome and metagenome distance
   estimation using MinHash. *Genome Biol.* 2016;17:132.
2. Chawla NV, Bowyer KW, Hall LO, Kegelmeyer WP. SMOTE: Synthetic minority over-sampling
   technique. *J Artif Intell Res.* 2002;16:321-357.
3. Saito T, Rehmsmeier M. The precision-recall plot is more informative than the ROC plot when
   evaluating binary classifiers on imbalanced datasets. *PLoS One.* 2015;10(3):e0118432.
4. Olson RD, Assaf R, Brettin T, et al. Introducing the Bacterial and Viral Bioinformatics
   Resource Center (BV-BRC). *Nucleic Acids Res.* 2023. https://www.bv-brc.org