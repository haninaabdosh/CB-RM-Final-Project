---
title: "Ciprofloxacin Resistance Prediction in *Escherichia coli*"
output:
  github_document:
    toc: true
    toc_depth: 2
---

A reproducible computational biology and machine-learning project investigating how antimicrobial-resistance annotations, class imbalance, and bacterial population structure influence the prediction of ciprofloxacin susceptibility in *Escherichia coli*.

> **Project status:** Academic research project. Results are retrospective computational analyses, not a clinical diagnostic tool or validated clinical decision-support system.

# 1. Project Overview

Antimicrobial resistance (AMR) is a major public-health challenge. Fluoroquinolones, including ciprofloxacin, are widely used antibiotics, but bacterial resistance can develop through multiple genetic mechanisms.

In *Escherichia coli*, important mechanisms include mutations in the quinolone-resistance-determining regions of DNA gyrase and topoisomerase IV, as well as plasmid-mediated resistance mechanisms.

This project develops a computational pipeline to investigate ciprofloxacin susceptibility prediction using publicly available *E. coli* genome assemblies and phenotype records.

The project combines:

- Phenotype curation using BV-BRC laboratory evidence records.
- Genome acquisition and integrity verification.
- Genome quality assessment.
- Custom Mash-inspired MinHash sketching and genomic distance calculation.
- Population structure characterization.
- Random and lineage-aware data partitioning.
- AMRFinderPlus genomic annotation.
- Binary genomic feature engineering.
- Logistic Regression and Random Forest classification.
- Class imbalance experiments using class weighting and SMOTEN.
- Repeated experimental evaluation.
- Prediction integrity auditing.
- Statistical summaries and final visualizations.

The central methodological objective is to understand how class imbalance and bacterial population structure influence model evaluation.

Two different evaluation strategies are investigated:

1. **Random splitting:** Related genomes may appear in both training and testing datasets.
2. **Lineage-aware splitting:** Genomes belonging to the same operational lineage cluster remain within the same partition.

These strategies represent different generalization scenarios and provide complementary information about model performance.

# 2. Research Questions

1. How accurately can ciprofloxacin susceptibility be predicted using AMRFinderPlus-derived genomic annotations?
2. How does the proportion of susceptible genomes in training data influence susceptible-class recall and other classification metrics?
3. Do class weighting and SMOTEN improve susceptible-class detection when susceptible examples are underrepresented?
4. How does bacterial population structure influence model performance under random and lineage-aware evaluation?
5. Do quinolone-associated genetic annotations exhibit expected prevalence differences between susceptible and resistant genomes?
6. Can prediction outputs be independently audited to verify that every prediction corresponds to the correct held-out genome and experimental fold?

The project is comparative and exploratory. It does not attempt to establish clinical breakpoints, prove genetic causality, or demonstrate clinical readiness.

# 3. Study Design at a Glance

| Component | Description |
|---|---|
| Organism | *Escherichia coli* |
| Antimicrobial | Ciprofloxacin |
| Final cohort | 4,000 genomes |
| Phenotype classes | Susceptible and Resistant |
| Susceptible genomes | 2,789 |
| Resistant genomes | 1,211 |
| Annotation tool | AMRFinderPlus |
| Feature sets | AMR, Quinolone, All Annotations |
| Classification models | Logistic Regression, Random Forest |
| Imbalance strategies | Baseline, ClassWeighting, SMOTEN |
| Training susceptible shares | 5%, 10%, 20%, 50% |
| Split strategies | Random, Lineage-aware |
| Repeated runs | 3 |
| Folds per repeat | 3 |
| Total model fits | 1,296 |
| Prediction records | 1,728,000 |

The positive class is defined as:

```text
Susceptible = 1
Resistant   = 0
```

This definition is important when interpreting recall, precision, F1-score, and average precision.

# 4. Data Sources and Cohort Construction

## 4.1 BV-BRC Phenotype Records

Genome metadata and antimicrobial phenotype evidence were obtained from the Bacterial and Viral Bioinformatics Resource Center (BV-BRC).

The phenotype curation process focused on ciprofloxacin records with laboratory/phenotype evidence:

1. Selecting records associated with ciprofloxacin.
2. Retaining records labelled `Susceptible` or `Resistant`.
3. Excluding intermediate and other phenotype categories.
4. Removing records without usable genome identifiers.
5. Grouping eligible records by genome identifier.
6. Retaining genomes with one eligible label or multiple concordant labels.
7. Excluding genomes with conflicting eligible phenotype labels.

Genomes with conflicting labels were excluded instead of assigning an arbitrary phenotype.

The initial curation audit covered 7,992 genomes with eligible records. Eighteen genomes had conflicting labels and were excluded.

```math
\frac{18}{7992}\times100 \approx 0.225\%
```

The remaining 7,974 genomes had concordant phenotype evidence.

Some disagreements involved different publications and testing methods, including:

- Agar dilution versus MIC records.
- Broth dilution versus disk diffusion.
- Different laboratory standards.

These disagreements demonstrate why conflicting phenotype records should not be silently combined.

## 4.2 Final Cohort Selection

A reproducible sample of 4,000 genomes was selected using random seed `42`.

The final cohort was verified against the original BV-BRC ciprofloxacin phenotype records.

| Characteristic | Result |
|---|---|
| Selected genomes | 4,000 |
| Genomes with phenotype evidence | 4,000 |
| Conflicting labels | 0 |
| Genomes with one eligible record | 3,337 |
| Genomes with two concordant records | 663 |
| Susceptible genomes | 2,789 |
| Resistant genomes | 1,211 |

The project uses the BV-BRC `Resistant Phenotype` labels as supplied. It does not independently recalculate susceptibility using MIC values or apply CLSI/EUCAST breakpoints.

Multiple records for one genome are evidence records and should not automatically be interpreted as independent biological tests.

# 5. Genome Acquisition and Quality Assessment

## 5.1 Genome Downloads

Genome assemblies were retrieved for the selected 4,000 genomes and stored under `raw_data/genomes/`.

The acquisition pipeline used the BV-BRC genome endpoint and incorporated:

- Compressed response handling.
- Gzip decompression.
- FASTA header validation.
- Expected contig-count checks where available.
- Temporary file handling.
- Validation before finalizing downloads.
- Retry mechanisms.

| Download check | Result |
|---|---|
| Expected genome IDs | 4,000 |
| Unique genome IDs | 4,000 |
| Complete downloads | 4,000 |
| Incomplete downloads | 0 |
| Missing downloads | 0 |
| Corrupt downloads | 0 |
| Newly downloaded genomes | 3,917 |
| Previously available genomes | 83 |
| Failed downloads | 0 |

The 83 skipped genomes were already present locally and were not considered failed downloads.

## 5.2 Genome Quality Assessment

| Statistic | Result |
|---|---|
| Median genome length | 5,092,572 bp |
| Median contig count | 116 |
| Median N50 | 190,148 bp |
| Median completeness | 99.78% |
| Minimum completeness | 92.87% |
| Genomes below 90% completeness | 0 |
| Genomes below 95% completeness | 3 |

Contamination information was available for 1,319 genomes and unavailable for 2,681 genomes.

Among genomes with available contamination estimates:

- Median contamination: 0.11
- Maximum contamination: 6.94
- Genomes above 5: 2
- Genomes above 2: 13

Missing contamination measurements were treated as missing values rather than zero. No additional arbitrary quality threshold was applied to exclude genomes from the final cohort.

# 6. Population Structure and Mash-Inspired Distances

## 6.1 MinHash Sketching

The project implements a custom Mash-inspired MinHash workflow in `src/mashlite.py`, which estimates genomic similarity using k-mer sketches.

| Parameter | Value |
|---|---|
| K-mer length | 21 |
| Sketch size | 1,000 |
| K-mer representation | Canonical |
| Hashing | Custom SplitMix-like finalizer |
| Selection | Bottom-s hashes |

Canonical k-mers ensure that reverse-complement equivalents are represented consistently. The implementation uses Jaccard-based comparisons and a Mash-style distance transformation.

**Important:** This is a custom Mash-inspired implementation, not a claim of bit-for-bit compatibility with the official Mash software.

Synthetic validation included:

- Identical sequences producing distance zero.
- Reverse-complement sequences producing distance zero.
- Mutation-rate tests demonstrating expected distance behaviour.

## 6.2 Distance Matrix Construction

Sketches were generated for all 4,000 selected genomes, producing a 4000 × 4000 pairwise distance matrix.

Validation confirmed:

- All expected genomes were represented.
- No missing or unusable sketches.
- All sketches had the expected length.
- All distances were finite.
- The matrix was symmetric.
- The diagonal contained zeros.

The observed maximum distance was approximately `0.2195313`. The matrix and genome identifier mapping were stored under `processed_data/mash/`.

## 6.3 Lineage Clustering

Single-linkage clustering was used to derive operational genome groups from the distance matrix.

The threshold-selection procedure sought the coarsest threshold satisfying:

- Maximum cluster share no greater than 20%.
- At least 50 clusters.
- Singleton share no greater than 20%.

The selected clustering threshold was `0.00811`.

| Characteristic | Result |
|---|---|
| Total genomes | 4,000 |
| Genomes with known ST | 3,970 |
| Number of clusters | 196 |
| Largest cluster share | 17.2% |
| Singleton clusters | 98 |
| Singleton share | 2.5% |
| Mean cluster size | 20.4 |
| Median cluster size | 1.5 |
| Largest cluster | 688 |

Comparison with MLST assignments:

| Metric | Result |
|---|---|
| V-measure | 0.832 |
| Homogeneity | 0.714 |
| Completeness | 0.997 |

Cluster composition:

- 113 susceptible-only clusters.
- 38 resistant-only clusters.
- 45 mixed clusters.

Cluster sizes were highly skewed, with many small clusters and a small number of large clusters.

These groups are operational clusters generated using the selected distance threshold. They should not automatically be interpreted as formal taxonomic lineages or epidemiological transmission clusters.

## 6.4 Three-Fold Lineage-Aware Assignment

An initial `StratifiedGroupKFold` attempt produced unsuitable fold distributions because some groups were large or contained only one phenotype class.

A three-fold group assignment was therefore constructed using an optimization-based assignment procedure while preserving cluster integrity.

The resulting folds contained approximately:

- 1,333–1,334 genomes each.
- 929–930 susceptible genomes each.
- 403–404 resistant genomes each.

No cluster was divided across folds.

For lineage-aware partitions, the median nearest-training-genome Mash distance was approximately `0.01048`. This is a descriptive measure of genetic separation between held-out genomes and their nearest training genomes.

## 6.5 Random Versus Lineage-Aware Partitions

Three repeated partition seeds were used: `42`, `123`, and `2026`.

Each repeat partitions the full cohort into three folds. For each fold, one fold is used for testing and the remaining two are used for training.

### Random splitting

Random partitions allow related genomes to occur in both training and testing datasets.

- Average shared lineages: 77.33.
- Approximately 97.07% of test genomes belonged to clusters also represented in training.
- Median nearest-training Mash distance: approximately 0.00108.

### Lineage-aware splitting

Lineage-aware partitions preserve clusters intact.

- Shared clusters between training and test: 0.
- Median nearest-training Mash distance: approximately 0.01048.

The median nearest-training distance was approximately 9.7 times larger under lineage-aware splitting. The two split strategies therefore evaluate different generalization scenarios.

# 7. AMRFinderPlus Annotation and Feature Construction

## 7.1 AMRFinderPlus Configuration

| Parameter | Value |
|---|---|
| AMRFinderPlus version | 4.2.7 |
| Database version | 2026-10-29.1 |
| Organism | Escherichia |
| Additional annotation | `--plus` |
| Threads | 4 |
| Input | Genome nucleotide FASTA |

The database release was recorded to support reproducibility. The analysis generated individual tab-separated result files for the 4,000 genomes.

| Check | Result |
|---|---|
| Expected genomes | 4,000 |
| Successful genomes | 4,000 |
| Failed genomes | 0 |
| Missing result files | 0 |
| Unexpected result files | 0 |
| Empty result files | 0 |
| Invalid result files | 0 |

### Input limitation

The workflow used nucleotide genome assemblies without protein FASTA or PGAP GFF files. AMRFinderPlus therefore performed the applicable nucleotide-based translated searches and mutation searches. The workflow should not be described as supplying a complete protein/GFF annotation set.

## 7.2 Annotation Summary

| Annotation category | Records |
|---|---|
| AMR | 42,510 |
| VIRULENCE | 63,059 |
| STRESS | 18,260 |
| **Total** | **123,829** |

There were 826 unique annotation features.

## 7.3 Feature Matrix Construction

The annotation results were converted into genome-by-feature binary matrices.

| Feature matrix | Dimensions | Description |
|---|---|---|
| `amr_features.csv` | 4,000 × 645 | Genome ID + 644 AMR features |
| `quinolone_features.csv` | 4,000 × 46 | Genome ID + 45 quinolone features |
| `all_annotation_features.csv` | 4,000 × 827 | Genome ID + 826 annotation features |
| `feature_dictionary.csv` | 826 entries | Feature reference |
| `amrfinder_annotations_long.csv` | 123,829 records | Long-form annotation data |

All feature matrices were checked for consistent genome IDs and row ordering. Binary feature matrices contained no missing values.

The AMR and all-annotation matrices had no all-zero genomes. The quinolone-only matrix contained 2,272 genomes with none of the 45 selected quinolone features detected. This is an observed feature pattern, not a missing-data condition.

No arbitrary low-prevalence filtering was applied. A total of 502 out of 644 AMR features occurred in fewer than ten genomes.

## 7.4 Quinolone-Related Features

The quinolone feature set includes annotations associated with `gyrA`, `gyrB`, `parC`, `parE`, `qnr`, and `aac(6')-Ib-cr`.

| Gene / mechanism | Biological role |
|---|---|
| `gyrA`, `gyrB` | DNA gyrase subunits |
| `parC`, `parE` | Topoisomerase IV subunits |
| `qnr` | Plasmid-mediated protection of target enzymes |
| `aac(6')-Ib-cr` | Modification of certain fluoroquinolones |

Examples of overall feature prevalence:

| Feature | Prevalence |
|---|---|
| `gyrA_S83L` | 33.625% |
| `parC_S80I` | 27.700% |
| `gyrA_D87N` | 26.525% |
| `parE_I529L` | 11.925% |
| `parC_E84V` | 8.825% |
| `aac(6')-Ib-cr5` | 6.950% |
| `parE_S458A` | 6.600% |
| `qnrS1` | 4.300% |

The presence of an annotation does not independently establish a resistance phenotype. Genetic background, combinations of mutations, expression, and testing conditions can influence observed susceptibility.

# 8. Exploratory Quinolone-Feature Association Analysis

An exploratory association analysis compared quinolone-feature prevalence between susceptible and resistant genomes using:

- Fisher's exact tests.
- Benjamini–Hochberg false-discovery-rate adjustment.
- Resistant-minus-susceptible prevalence differences.

Results:

- 29 of 45 features had adjusted p-values below 0.05.
- 40 features were more prevalent among resistant genomes.
- 5 features were more prevalent among susceptible genomes.

| Feature | Susceptible prevalence | Resistant prevalence | Difference (R − S) |
|---|---|---|---|
| `parC_S80I` | 0.6812% | 89.9257% | +89.2444 pp |
| `gyrA_S83L` | 6.8842% | 95.2106% | +88.3264 pp |
| `gyrA_D87N` | 0.6812% | 86.0446% | +85.3633 pp |
| `parC_E84V` | — | — | +28.7942 pp |
| `parE_I529L` | — | — | +24.9403 pp |
| `aac(6')-Ib-cr5` | — | — | +22.2456 pp |
| `parE_S458A` | — | — | +21.0896 pp |
| `parE_L416F` | — | — | +10.0385 pp |
| `qnrS1` | — | — | +6.2682 pp |

Dashes indicate that exact group-specific prevalence values should be taken from the generated association-results table.

This analysis is exploratory and descriptive. The features were selected because of their quinolone-related annotation scope, and their association with resistance is biologically expected.

The analysis does not demonstrate:

- Genetic causality.
- Novel resistance mechanisms.
- Independent validation.
- Clinical prediction performance.

Extremely small p-values may be represented as zero due to numerical underflow. They should not be interpreted as literal probability zero.

# 9. Machine-Learning Experiment Design

## 9.1 Feature Sets

| Feature set | Number of features | Contents |
|---|---|---|
| AMR | 644 | Antimicrobial-resistance-related annotations |
| Quinolone | 45 | Selected quinolone-related resistance annotations |
| All annotations | 826 | AMR, virulence, and stress annotations |

## 9.2 Classification Models

| Model | Configuration | Role |
|---|---|---|
| Logistic Regression | `max_iter = 2000` | Relatively interpretable linear baseline |
| Random Forest | `n_estimators = 200` | Captures nonlinear relationships and feature interactions |

The feature matrices were binary, so no feature scaling was used.

Genome IDs, phenotype labels, biosample identifiers, laboratory methods, standards, test counts, and MLST/ST metadata were excluded from predictors. MLST/ST was excluded to avoid directly supplying the population-structure grouping variable to the classifiers.

## 9.3 Training-Set Class Imbalance

Four susceptible-class proportions were evaluated: **5%, 10%, 20%, and 50%**.

The training sample size was held constant at **N = 849**. The test folds retained their natural class distributions and were not resampled.

## 9.4 Imbalance Strategies

| Strategy | Description |
|---|---|
| Baseline | Standard model fitting without additional imbalance intervention |
| ClassWeighting | Class weights increase the contribution of the underrepresented class |
| SMOTEN | Synthetic minority-class oversampling for categorical features (`k_neighbors = 5`) |

Resampling was applied only to the training data. The held-out test data remained unchanged. The same selected original training observations were used across strategies within each experimental condition.

## 9.5 Repeated Experimental Design

| Dimension | Values |
|---|---|
| Feature sets | 3 |
| Models | 2 |
| Imbalance strategies | 3 |
| Susceptible shares | 4 |
| Split strategies | 2 |
| Repeats | 3 |
| Folds per repeat | 3 |

```math
3 \times 2 \times 3 \times 4 \times 2 \times 3 \times 3 = 1296
```

The project completed **1,296 model fits**.

### Deterministic Sampling

A deterministic seed was derived for each experimental condition:

```text
seed = 420000 + split_index * 10000 + repeat * 1000 + fold * 100 + share
```

This ensured reproducible training samples and consistent comparisons across feature sets, models, and imbalance strategies.

## 9.6 Prediction Generation

The experiment runner generated **1,728,000 prediction records**, including experimental condition identifiers, genome IDs, true labels, predicted labels, and predicted probabilities.

Additional outputs include:

- Fold-level metrics.
- Pooled repeat metrics.
- Summary metrics.
- Paired strategy comparisons.
- Split comparisons.
- Detailed performance breakdowns.

# 10. Evaluation Metrics

The positive class is **Susceptible = 1**.

**Recall / Sensitivity:** proportion of susceptible genomes correctly identified as susceptible.

```math
\mathrm{Recall} = \frac{TP}{TP+FN}
```

**Precision:** proportion of genomes predicted susceptible that are actually susceptible.

```math
\mathrm{Precision} = \frac{TP}{TP+FP}
```

**Specificity:** proportion of resistant genomes correctly identified as resistant.

```math
\mathrm{Specificity} = \frac{TN}{TN+FP}
```

**Balanced accuracy:** average of susceptible recall and resistant specificity.

```math
\mathrm{BA} = \frac{\mathrm{Recall}+\mathrm{Specificity}}{2}
```

**F1-score:** harmonic mean of precision and recall.

```math
F1 = 2\cdot\frac{\mathrm{Precision}\cdot \mathrm{Recall}}{\mathrm{Precision}+\mathrm{Recall}}
```

**Average precision:** summarizes precision-recall ranking performance using Susceptible as the positive class.

Metrics were evaluated at fold, repeat, and aggregated levels. Random and lineage-aware comparisons were paired by corresponding experimental configuration.

# 11. Results

## 11.1 Effect of Training Susceptible Share

Descriptive mean performance across feature sets, models, split designs, and repeats:

| Susceptible share | Strategy | Recall | Precision | Specificity | Balanced accuracy | F1 | AP |
|---|---|---|---|---|---|---|---|
| 5% | Baseline | 0.7332 | 0.9909 | 0.9844 | 0.8588 | 0.8350 | 0.9874 |
| 5% | ClassWeighting | 0.9052 | 0.9850 | 0.9675 | 0.9363 | 0.9412 | 0.9886 |
| 5% | SMOTEN | 0.8092 | 0.9882 | 0.9773 | 0.8933 | 0.8848 | 0.9869 |
| 10% | Baseline | 0.8605 | 0.9892 | 0.9784 | 0.9194 | 0.9194 | 0.9895 |
| 10% | ClassWeighting | 0.9523 | 0.9826 | 0.9609 | 0.9566 | 0.9668 | 0.9896 |
| 10% | SMOTEN | 0.9023 | 0.9861 | 0.9704 | 0.9363 | 0.9412 | 0.9889 |
| 20% | Baseline | 0.9316 | 0.9869 | 0.9714 | 0.9515 | 0.9583 | 0.9900 |
| 20% | ClassWeighting | 0.9708 | 0.9815 | 0.9576 | 0.9642 | 0.9760 | 0.9901 |
| 20% | SMOTEN | 0.9566 | 0.9838 | 0.9634 | 0.9600 | 0.9698 | 0.9897 |
| 50% | Baseline | 0.9836 | 0.9780 | 0.9491 | 0.9663 | 0.9808 | 0.9906 |
| 50% | ClassWeighting | 0.9830 | 0.9781 | 0.9494 | 0.9662 | 0.9805 | 0.9905 |
| 50% | SMOTEN | 0.9836 | 0.9781 | 0.9491 | 0.9664 | 0.9808 | 0.9906 |

Susceptible recall improvement over baseline, in percentage points:

| Susceptible share | ClassWeighting | SMOTEN |
|---|---|---|
| 5% | +17.20 | +7.60 |
| 10% | +9.18 | +4.18 |
| 20% | +3.92 | +2.50 |

These improvements were accompanied by modest reductions in precision and specificity. At 50% susceptible training share, all three strategies produced very similar aggregate results. Average precision changed relatively little across strategies.

These findings are descriptive averages, not guarantees of performance on new datasets.

## 11.2 Feature and Model Observations

The Quinolone Logistic Regression model with class weighting produced strong susceptible recall under several low-prevalence conditions.

| Susceptible share | Split | Recall |
|---|---|---|
| 5% | Lineage-aware | 0.9878 |
| 5% | Random | 0.9834 |
| 10% | Lineage-aware | 0.9921 |
| 10% | Random | 0.9921 |

At 20% susceptible share, this model also produced strong recall.

The All Annotations feature set did not consistently outperform smaller feature sets, so adding more features does not automatically improve predictive generalization. At 50% susceptible training share, the differences among imbalance strategies became small.

## 11.3 Random Versus Lineage-Aware Evaluation

Mean differences (**Random − Lineage-aware**) across 72 configuration-level comparisons:

| Metric | Mean difference (pp) | Direction |
|---|---|---|
| Average precision | +0.2125 | Random higher in 72/72 |
| Balanced accuracy | −0.0079 | Mixed |
| F1 | −0.1133 | Lineage-aware higher in 47/72 |
| Precision | +0.1666 | Random higher in 69/72 |
| Recall | −0.3957 | Lineage-aware higher in 54/72 |
| Specificity | +0.3800 | Random higher in 69/72 |

Across all three repeated runs, lineage-aware splitting consistently produced higher susceptible-class recall than random splitting. The mean difference in recall ranged from approximately −0.618 to −0.129 percentage points.

Conversely, random splitting consistently yielded higher specificity, precision, and average precision. Balanced accuracy and F1 varied in the direction of their differences across repeats.

### Interpretation

Population-structure-aware evaluation changes class-specific predictive performance, but its effect on aggregate metrics is not uniform. With only three independent repeat seeds, these differences are interpreted descriptively rather than as evidence of statistically significant effects.

## 11.4 Overall Findings

1. Training-set class composition strongly affects susceptible-class recall.
2. Class weighting was particularly effective under severe susceptible-class undersampling.
3. SMOTEN improved recall relative to baseline in several imbalanced conditions.
4. Random and lineage-aware splitting measure different generalization scenarios.
5. Larger feature sets do not necessarily produce better performance.
6. High average precision does not independently demonstrate clinical validity.

# 12. Integrity, Reproducibility, and Validation

A prediction-integrity audit was performed against the saved prediction outputs and fold manifests.

## 12.1 Audit Results

| Artifact | Expected / observed rows |
|---|---|
| Fold metrics | 1,296 |
| Pooled repeat metrics | 432 |
| Summary metrics | 144 |
| Repeat-level summary | 144 |
| Split comparison | 72 |
| Predictions | 1,728,000 |
| Fold manifest | 24,000 |

The audit confirmed:

- 4,000 unique prediction genomes.
- 432 unique experimental conditions.
- 432 condition/repeat groups.
- 1,296 condition/fold groups.
- No duplicate fold-manifest assignments.
- Every genome assigned to one fold per repeat.
- Every prediction assigned to its expected held-out test fold.
- Prediction labels matched expected phenotype labels.
- Predicted probabilities were within `[0, 1]`.
- No duplicate condition/genome prediction records.
- Every condition/repeat covered all 4,000 genomes.
- Fold sizes matched the manifests.
- No missing prediction values.

**Overall prediction integrity audit: PASS.**

## 12.2 Recorded SHA-256 Hashes

| Artifact | SHA-256 |
|---|---|
| Prediction file | `3775e344de78b29fc1bdef3ccd7d58d1c90dd138beb65f07c3d85d41f0805018` |
| Random-fold manifest | `1224c864306785ac17e9bb8ad514f1a16b07bb25db1be472dd64e8d1bc3c2169` |
| Group-fold manifest | `65b1a15c92157435367b362f5c5b2f7da03954d0e785d9c92e88f902a9234c9e` |

These hashes allow verification that the corresponding files have not changed. Regenerated files may have different hashes even if the analysis is methodologically equivalent.

# 13. Repository Structure

The tree documents the principal project scripts and known analysis artifacts. Large generated data, caches, temporary files, and individual per-genome outputs may be excluded from GitHub.

```text
CB-RM-Final-Project/
│
├── README.md
├── .gitignore
│
├── data_cleaning.py
├── download_genomes.py
├── run_amrfinder.py
├── benchmark_amrfinder.py
├── sketch_genomes.py
├── build_distance_matrix.py
├── lineage_clusters.py
├── generate_repeated_group_folds.py
├── generate_repeated_random_folds.py
├── explore_group_folds.py
├── explore_group_folds_3fold.py
├── compare_split_distances.py
├── check_mash.py
│
├── src/
│   ├── mashlite.py
│   ├── metrics.py
│   └── sampling.py
│
├── experiments/
│   ├── run_experiments.py
│   ├── summarize_experiments.py
│   ├── aggregate_repeat_results.py
│   ├── compare_split_results.py
│   ├── analyze_strategy_effects.py
│   ├── audit_prediction_integrity.py
│   └── plot_final_results.py
│
├── raw_data/
│   ├── BVBRC_genome.zip
│   ├── BVBRC_genome_amr.csv
│   ├── genomes/
│   └── test_downloads/
│
├── processed_data/
│   ├── clean_dataset.csv
│   ├── cohort_summary.csv
│   ├── funnel.csv
│   ├── qc_thresholds.csv
│   ├── genome_ids_to_download.csv
│   ├── genome_ids_to_download_4000.csv
│   ├── test_amr_features.csv
│   ├── features/
│   ├── figures/
│   ├── folds/
│   │   ├── folds.csv
│   │   ├── group_assignment_preview.csv
│   │   ├── group_assignment_preview_3fold.csv
│   │   ├── group_folds_repeated_preview.csv
│   │   ├── group_folds_repeated_summary.csv
│   │   ├── random_folds_repeated_preview.csv
│   │   ├── random_folds_repeated_summary.csv
│   │   ├── nn_distance.csv
│   │   ├── split_distance_comparison.csv
│   │   ├── split_nearest_distances.csv
│   │   └── training_size.json
│   ├── lineage/
│   │   ├── lineage_choice.json
│   │   ├── lineage_clusters.csv
│   │   └── threshold_sweep.csv
│   └── mash/
│       └── mash_ids.csv
│
├── results/
│   ├── amrfinder_full_4000/
│   ├── download_logs/
│   ├── figures/
│   │   ├── figure1_susceptible_recall.png
│   │   ├── figure1_susceptible_recall.pdf
│   │   ├── figure2_balanced_accuracy.png
│   │   ├── figure2_balanced_accuracy.pdf
│   │   ├── figure3_split_comparison.png
│   │   ├── figure3_split_comparison.pdf
│   │   ├── figure4_feature_model_comparison.png
│   │   └── figure4_feature_model_comparison.pdf
│   ├── model_experiments/
│   │   ├── fold_metrics.csv
│   │   ├── pooled_repeat_metrics.csv
│   │   ├── predictions.csv.gz
│   │   ├── repeat_level_summary.csv
│   │   ├── run_config.json
│   │   ├── split_comparison.csv
│   │   ├── summary_metrics.csv
│   │   └── additional comparison tables
│   └── validation/
│       ├── prediction_integrity_audit.json
│       └── prediction_integrity_audit.txt
│
└── figures/
    ├── by_country.png
    ├── by_st.png
    ├── by_year.png
    ├── class_balance.png
    ├── nn_distance.png
    ├── qc_distributions.png
    └── quality_by_label.png
```

## 13.1 Main Script Responsibilities

| Script | Responsibility |
|---|---|
| `data_cleaning.py` | Curate phenotype records and construct the analysis cohort |
| `download_genomes.py` | Retrieve and validate genome assemblies |
| `sketch_genomes.py` | Generate genome MinHash sketches |
| `src/mashlite.py` | Mash-inspired k-mer sketching and distance calculation |
| `build_distance_matrix.py` | Generate pairwise genome distances |
| `lineage_clusters.py` | Explore threshold selection and assign clusters |
| `generate_repeated_group_folds.py` | Generate repeated lineage-aware folds |
| `generate_repeated_random_folds.py` | Generate repeated random folds |
| `run_amrfinder.py` | Execute AMRFinderPlus |
| `benchmark_amrfinder.py` | Benchmark or audit AMRFinderPlus execution |
| `experiments/run_experiments.py` | Execute the full model experiment |
| `experiments/summarize_experiments.py` | Summarize experimental outputs |
| `experiments/aggregate_repeat_results.py` | Aggregate repeated-run metrics |
| `experiments/compare_split_results.py` | Compare split strategies |
| `experiments/analyze_strategy_effects.py` | Analyze imbalance-strategy effects |
| `experiments/audit_prediction_integrity.py` | Audit prediction-to-fold consistency |
| `experiments/plot_final_results.py` | Generate final figures |
| `compare_split_distances.py` | Compare genetic separation across split strategies |
| `check_mash.py` | Validate the Mash-inspired workflow |
| `explore_group_folds.py` | Explore group-aware fold construction |
| `explore_group_folds_3fold.py` | Explore three-fold group assignment |

Always inspect the script configuration and command-line arguments before executing it. Some operations are computationally expensive, particularly genome downloads, AMRFinderPlus annotation, distance-matrix generation, and the full repeated model experiments.

# 14. Software and Computational Environment

The project was developed on macOS with AMRFinderPlus 4.2.7 (database 2026-10-29.1).

The Python workflow uses pandas, NumPy, scikit-learn, joblib, and imbalanced-learn. Exact dependency versions should be captured from the final environment before claiming fully pinned reproducibility.

```{bash, eval=FALSE}
python --version
python -m pip freeze
```

For Conda environments:

```{bash, eval=FALSE}
conda env export --no-builds > environment.yml
```

Virtual environments such as `.venv/` and `venv/` should not be committed to the repository.

# 15. Reproducing the Workflow

| Step | Stage | Main output |
|---|---|---|
| 1 | Phenotype curation | Cleaned cohort |
| 2 | Genome acquisition | Validated genome assemblies |
| 3 | Genome quality assessment | QC summaries and figures |
| 4 | MinHash sketching | Genome sketches |
| 5 | Distance calculation | Pairwise distance matrix |
| 6 | Lineage clustering | Cluster assignments |
| 7 | Fold construction | Random and lineage-aware manifests |
| 8 | AMRFinderPlus annotation | Per-genome annotation results |
| 9 | Feature engineering | Binary feature matrices |
| 10 | Exploratory association analysis | Quinolone association table |
| 11 | Model experiments | Predictions and fold metrics |
| 12 | Result aggregation | Summary and paired comparisons |
| 13 | Integrity audit | Validation report |
| 14 | Visualization | Final figures |

Command-line arguments and paths are defined by the individual scripts and their configuration. Where validated outputs already exist, reuse them instead of repeating computationally expensive stages.

## 15.1 Running the pipeline

All scripts read and write files only. Run them from the repository root, in this order.

```bash
pip install -r requirements.txt

# --- cohort and genomes ---
python data_cleaning.py                   # BV-BRC exports -> clean_dataset.csv, funnel.csv
python download_genomes.py                # manifest -> raw_data/genomes/*.fna

# --- lineage inference ---
python check_mash.py                      # validates the MinHash code; needs no data
python sketch_genomes.py                  # genomes -> MinHash sketches
python build_distance_matrix.py           # sketches -> mash_distance.npy
python lineage_clusters.py                # distances -> lineage_clusters.csv

# --- fold construction ---
python generate_repeated_group_folds.py   # lineage-aware folds
python generate_repeated_random_folds.py  # random folds
python compare_split_distances.py         # measures leakage removed by each split

# --- annotation ---
python benchmark_amrfinder.py             # optional: timing pilot
python run_amrfinder.py                   # full cohort annotation

# --- experiments and analysis ---
python experiments/run_experiments.py          # the 144-condition grid -> predictions.csv.gz
python experiments/summarize_experiments.py    # fold, repeat and overall metrics
python experiments/aggregate_repeat_results.py
python experiments/analyze_strategy_effects.py # RQ2, RQ3
python experiments/compare_split_results.py    # RQ4
python experiments/audit_prediction_integrity.py
python experiments/plot_final_results.py       # figures 1-4
```

`download_genomes.py`, `sketch_genomes.py` and `experiments/run_experiments.py` are resumable:
re-running them skips work already on disk, so an interrupted run continues.

**Note on a fresh clone.** `results/model_experiments/predictions.csv.gz` and
`processed_data/mash/*.npy` are excluded from git because of their size. The derived summaries
and figures are committed, but regenerating them from scratch requires re-running the stages
that produce those two intermediates.


# 16. Data and Artifact Management

| Directory | Approximate size |
|---|---|
| `raw_data/` | 7.7 GB |
| `processed_data/` | 123 MB |
| `results/` | 98 MB |
| `src/` | 60 KB |
| `experiments/` | 72 KB |
| `figures/` | 336 KB |

The full local dataset should not automatically be uploaded to GitHub.

**Recommended GitHub contents:**

- Source code and experiment scripts.
- README documentation.
- Dependency and environment specifications.
- Compact cohort metadata, where redistribution is permitted.
- Fold manifests and relevant previews.
- Summary metrics and selected final figures.
- Integrity audit reports.

**Recommended exclusions:**

- Downloaded genome assemblies and raw source archives.
- Thousands of per-genome AMRFinderPlus result files.
- Execution logs.
- Large prediction datasets when better suited to a research data repository.
- Re-creatable distance matrices and large arrays.
- Temporary files, backups, and Python caches.
- Virtual environments and operating-system metadata.

A `.gitignore` rule only prevents new untracked files from being added. It does not remove files already committed in Git history. Before changing tracking or rewriting history, create a backup and inspect the remote repository state. Avoid force-pushing rewritten history to a shared repository without explicit agreement from all collaborators.

For large research artifacts, consider an institutional repository or versioned data archive with appropriate access controls and licensing.

# 17. Limitations and Interpretation

1. **Retrospective phenotype evidence:** BV-BRC records originate from different publications, laboratories, testing methods, and standards.
2. **No independent breakpoint recalculation:** CLSI or EUCAST MIC breakpoints were not applied independently.
3. **Repeated phenotype records:** Multiple records for one genome are not necessarily independent biological tests.
4. **Draft assembly limitations:** Assemblies may contain fragmented or missing genomic regions.
5. **Incomplete contamination metadata:** Estimates were unavailable for many genomes and were not treated as zero.
6. **Annotation limitations:** AMRFinderPlus output depends on the software version, database release, and input files.
7. **Nucleotide-only input:** The workflow did not supply protein FASTA or PGAP GFF files.
8. **Annotation versus phenotype:** Detecting an AMR-associated feature does not independently establish a resistance phenotype.
9. **Custom distance implementation:** The Mash-inspired implementation is not claimed to be equivalent to official Mash.
10. **Operational clusters:** Distance-threshold clusters are not formal taxonomic lineages or transmission clusters.
11. **Split-design differences:** Random and lineage-aware partitions represent different generalization settings.
12. **Limited repeats:** Three seeds support descriptive paired comparisons but not broad statistical-significance claims.
13. **Single organism and antimicrobial:** Results are specific to this *E. coli* ciprofloxacin cohort.
14. **No external clinical validation:** No prospective cohort, independent laboratory validation, or clinical utility assessment was performed.

# 18. Responsible Use

This repository is intended for academic research, computational biology, machine-learning experimentation, reproducibility studies, and methodological evaluation of population structure and class imbalance.

It is **not** intended for patient diagnosis, treatment selection, antimicrobial prescribing, clinical decision-making, or infection-control decisions.

Any future clinical application would require independent validation using appropriately designed clinical datasets, validated phenotype definitions, calibration assessment, external testing, and expert oversight.

# 19. Acknowledgements and References

## Data and Software Resources

- **BV-BRC:** Source of genome metadata and phenotype evidence.
- **AMRFinderPlus:** NCBI tool for identifying antimicrobial-resistance genes and associated determinants.
- **Mash:** Genome-distance methodology that inspired the custom MinHash workflow.
- **scikit-learn:** Machine-learning estimators, model evaluation, and data partitioning.
- **imbalanced-learn:** SMOTEN implementation used for training-set resampling.

## References to Complete Before Submission

1. BV-BRC platform publication and data-access date/version.
2. AMRFinderPlus publication and database release `2026-10-29.1`.
3. Mash publication.
4. scikit-learn software citation.
5. imbalanced-learn software citation.
6. Original publications or documentation for the phenotype-testing standards discussed.

## Project Integrity Statement

The reported final analysis used a 4,000-genome cohort and saved experiment outputs. The prediction-integrity audit passed the documented validation checks.

Reproducing identical outputs requires the same input data, software versions, AMRFinderPlus database release, random seeds, script configurations, feature definitions, and fold manifests. Changes to any of these should be documented as a new experimental run rather than silently combined with the reported results.