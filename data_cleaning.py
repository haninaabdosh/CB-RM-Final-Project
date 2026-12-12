#!/usr/bin/env python3
# Converted from the original Jupyter notebook.
from pathlib import Path

# Notebook cell 3
import os
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display

pd.set_option("display.max_columns", 40)
pd.set_option("display.width", 140)

# Set CB_BASE_DIR explicitly if the project folder lives somewhere else.
candidates = [os.environ.get("CB_BASE_DIR"), Path(__file__).resolve().parent]
base_dir = next((Path(c) for c in candidates if c and (Path(c) / "raw_data").exists()), None)
if base_dir is None:
    raise FileNotFoundError("Could not find a raw_data folder. Set CB_BASE_DIR to the project folder.")

raw_dir = base_dir / "raw_data"
out_dir = base_dir / "processed_data"
fig_dir = out_dir / "figures"
fig_dir.mkdir(parents=True, exist_ok=True)

amr = pd.read_csv(raw_dir / "BVBRC_genome_amr.csv", dtype=str, keep_default_na=False, na_values=[""])
meta_csv = raw_dir / "BVBRC_genome.csv"
meta_source = meta_csv if meta_csv.exists() else raw_dir / "BVBRC_genome.zip"
meta = pd.read_csv(meta_source, dtype=str, keep_default_na=False, na_values=[""])

print("project folder:", base_dir)
print("amr  :", amr.shape, "|", round((raw_dir / "BVBRC_genome_amr.csv").stat().st_size / 1e6, 1), "MB")
print("meta :", meta.shape, "|", round(meta_source.stat().st_size / 1e6, 1), "MB")

# Notebook cell 4
req_amr_cols = ["Genome ID", "Antibiotic", "Evidence", "Resistant Phenotype",
            "Laboratory Typing Method", "Testing Standard", "Measurement Value", "PubMed"]
req_meta_cols = ["Genome ID", "Species", "MLST", "Collection Year", "Isolation Country", "Size", "Contigs",
             "Contig N50", "Genome Quality", "Genome Status", "CheckM Contamination",
             "CheckM Completeness", "BioSample Accession"]

for name, df, need in [("amr", amr, req_amr_cols), ("meta", meta, req_meta_cols)]:
    missing_cols = [c for c in need if c not in df.columns]
    assert not missing_cols, f"{name}: missing columns {missing_cols}"

print("AMR columns:")
print(list(amr.columns))
print()
display(amr[["Genome ID", "Antibiotic", "Resistant Phenotype", "Laboratory Typing Method",
             "Testing Standard", "Evidence"]].head(4))
display(meta[["Genome ID", "Species", "Genome Status", "MLST", "Size", "Contigs", "BioSample Accession"]].head(4))

# Notebook cell 5
# E.coli data in metadata
ecoli_rows = meta[meta["Species"].str.startswith("Escherichia coli", na=False)]
filled = ecoli_rows.notna().mean().sort_values()

print(f"{(filled < 0.05).sum()} of {meta.shape[1]} metadata columns are under 5% filled for E. coli rows")
print("\nfill rate of the columns we plan to use:")
print(filled[req_meta_cols].round(3).sort_values().to_string())

# Notebook cell 7
print("rows:", len(amr), "| unique genomes:", amr["Genome ID"].nunique())

rows_per_genome = amr.groupby("Genome ID").size()
print("\nrows per genome:")
print(rows_per_genome.value_counts().sort_index().to_string())

n_phen = amr.groupby("Genome ID")["Resistant Phenotype"].nunique()
print("\ngenomes whose rows disagree on the phenotype:", int((n_phen > 1).sum()))
print("fully duplicated rows:", int(amr.duplicated().sum()))
print("rows that carry an actual MIC measurement value:", f"{amr['Measurement Value'].notna().mean():.1%}")

constant = [c for c in amr.columns if amr[c].nunique(dropna=False) == 1]
print("\ncolumns with a single value everywhere:", constant)

# Notebook cell 8
for col in ["Antibiotic", "Evidence", "Resistant Phenotype", "Laboratory Typing Method", "Testing Standard"]:
    print(f"--- {col}")
    print(amr[col].value_counts(dropna=False).to_string())
    print()

# Notebook cell 11
print("species:");        print(meta["Species"].value_counts(dropna=False).head(6).to_string())
print("\ngenome status:"); print(meta["Genome Status"].value_counts(dropna=False).to_string())
print("\ngenome quality:"); print(meta["Genome Quality"].value_counts(dropna=False).to_string())

is_ecoli = meta["Species"].str.startswith("Escherichia coli", na=False)
num_cols = ["Size", "Contigs", "Contig N50", "CheckM Contamination", "CheckM Completeness", "Collection Year"]
num = meta.loc[is_ecoli, num_cols].apply(pd.to_numeric, errors="coerce")

print("\nnumeric summary, E. coli rows only:")
print(num.describe(percentiles=[.01, .05, .5, .95, .99]).T.round(1).to_string())

print("\ngenome size (bp) by genome status, E. coli rows only:")
print(num["Size"].groupby(meta.loc[is_ecoli, "Genome Status"]).describe().round(0).to_string())

st_raw = meta["MLST"].str.extract(r"\.([^.]+)$")[0]
print("\nMLST: no value at all =", int(meta["MLST"].isna().sum()),
      "| value present but sequence type undetermined ('-') =", int((st_raw == "-").sum()))

# Notebook cell 14
funnel = []

def log(stage, df, id_col, n_before=None, note=""):
    """Add one line to the funnel: genomes left, genomes removed, class counts."""
    n = df[id_col].nunique()
    row = {"stage": stage, "n_genomes": n,
           "removed": None if n_before is None else n_before - n, "note": note}
    if "label" in df.columns:
        lab = df.drop_duplicates(id_col)["label"].value_counts()
        row["susceptible"] = int(lab.get("Susceptible", 0))
        row["resistant"] = int(lab.get("Resistant", 0))
    funnel.append(row)
    return n

a = amr.copy()
a["Genome ID"] = a["Genome ID"].str.strip()
n = log("amr: raw file", a, "Genome ID")

a = a[a["Antibiotic"].str.contains("ciprofloxacin", case=False, na=False)]
n = log("amr: ciprofloxacin only", a, "Genome ID", n)

a = a[a["Evidence"].str.lower().str.contains("laboratory|phenotype", na=False)]
n = log("amr: laboratory evidence only", a, "Genome ID", n)

a = a.assign(label=a["Resistant Phenotype"].str.strip().str.lower().map(
    {"resistant": "Resistant", "susceptible": "Susceptible"}))
a = a.dropna(subset=["label"])
n = log("amr: resistant or susceptible only", a, "Genome ID", n, note="intermediate/other dropped")

a = a[a["Genome ID"].notna() & (a["Genome ID"] != "")]
n = log("amr: valid genome id", a, "Genome ID", n)

pd.DataFrame(funnel)

# Notebook cell 15
n_labels = a.groupby("Genome ID")["label"].nunique()
conflict_ids = n_labels[n_labels > 1].index
print("genomes with conflicting labels:", len(conflict_ids))

cols = ["Genome ID", "label", "Laboratory Typing Method", "Testing Standard", "Measurement Value", "PubMed"]
display(a[a["Genome ID"].isin(conflict_ids[:5])].sort_values("Genome ID")[cols])

# Notebook cell 17
def norm_standard(x):
    """CLSI / clsi / 'CLSI M100-33rd' -> CLSI, and so on."""
    if pd.isna(x):
        return "unspecified"
    s = x.upper()
    has_clsi, has_eucast = "CLSI" in s, "EUCAST" in s
    if has_clsi and has_eucast:
        return "both"
    if has_clsi:
        return "CLSI"
    if has_eucast:
        return "EUCAST"
    return "other"

def collapse(values, missing):
    """One value if the rows agree, 'mixed' if they differ, ignoring missing ones."""
    vals = sorted(set(values) - {missing})
    if not vals:
        return missing
    return vals[0] if len(vals) == 1 else "mixed"

a["standard"] = a["Testing Standard"].map(norm_standard)
a["lab_method"] = a["Laboratory Typing Method"].fillna("unknown")

clean_amr = (
    a[~a["Genome ID"].isin(conflict_ids)]
    .groupby("Genome ID", as_index=False)
    .agg(label=("label", "first"),
         n_tests=("label", "size"),
         lab_method=("lab_method", lambda s: collapse(s, "unknown")),
         standard=("standard", lambda s: collapse(s, "unspecified")))
    .rename(columns={"Genome ID": "genome_id"})
)

assert clean_amr["genome_id"].is_unique
assert clean_amr["label"].isin(["Susceptible", "Resistant"]).all()

log("amr: dropped conflicting labels, one row per genome", clean_amr, "genome_id", n,
    note=f"{len(a)} test rows collapsed; conflicts removed: {len(conflict_ids)}")

print("clean_amr:", clean_amr.shape)
print(clean_amr["label"].value_counts().to_string())
print("\nnormalised testing standard:"); print(clean_amr["standard"].value_counts().to_string())
print("\nlab method:");                  print(clean_amr["lab_method"].value_counts().to_string())

# Notebook cell 19
m = meta.copy()
m["Genome ID"] = m["Genome ID"].str.strip()
n = log("meta: raw file", m, "Genome ID")

m = m[m["Species"].str.strip().str.startswith("Escherichia coli", na=False)]
n = log("meta: E. coli only", m, "Genome ID", n)

m = m[m["Genome ID"].notna() & (m["Genome ID"] != "")]
n = log("meta: valid genome id", m, "Genome ID", n)

n_before_rows = len(m)
m = m.drop_duplicates(subset="Genome ID", keep="first")
n = log("meta: unique genome id", m, "Genome ID", n, note=f"duplicate rows removed: {n_before_rows - len(m)}")

clean_meta = m[["Genome ID", "Species", "MLST", "Collection Year", "Isolation Country",
                "Size", "Contigs", "Contig N50", "Genome Quality", "Genome Status",
                "CheckM Contamination", "CheckM Completeness", "BioSample Accession"]].rename(columns={
    "Genome ID": "genome_id", "Species": "species", "MLST": "mlst", "Collection Year": "year",
    "Isolation Country": "country", "Size": "genome_length", "Contigs": "contigs",
    "Contig N50": "contig_n50", "Genome Quality": "genome_quality", "Genome Status": "genome_status",
    "CheckM Contamination": "checkm_contamination", "CheckM Completeness": "checkm_completeness",
    "BioSample Accession": "biosample"})

for col in ["year", "genome_length", "contigs", "contig_n50", "checkm_contamination", "checkm_completeness"]:
    clean_meta[col] = pd.to_numeric(clean_meta[col], errors="coerce")

print("clean_meta:", clean_meta.shape)
display(clean_meta.head(4))

# Notebook cell 21
st = clean_meta["mlst"].str.extract(r"\.([^.]+)$")[0].str.strip()
clean_meta["st"] = st.where(~st.isin(["", "-", "None"]))

bad_year = (clean_meta["year"] < 1900) | (clean_meta["year"] > 2026)
print("collection years set to missing (implausible):", int(bad_year.sum()))
clean_meta.loc[bad_year, "year"] = np.nan

print("sequence type known for", f"{clean_meta['st'].notna().mean():.1%}", "of all E. coli genomes in the file")
print("most common STs overall:"); print(clean_meta["st"].value_counts().head(8).to_string())

# Notebook cell 23
amr_ids, meta_ids = set(clean_amr["genome_id"]), set(clean_meta["genome_id"])
no_ecoli_meta = sorted(amr_ids - meta_ids)
print("labelled genomes with no E. coli metadata record:", len(no_ecoli_meta))

if no_ecoli_meta:
    where = meta[meta["Genome ID"].str.strip().isin(no_ecoli_meta)][["Genome ID", "Species", "Genome Status"]]
    print("found elsewhere in the metadata file:", len(where), "of", len(no_ecoli_meta))
    display(where)

merged = clean_amr.merge(clean_meta, on="genome_id", how="inner", validate="one_to_one")
assert (merged["species"] == "Escherichia coli").all()

log("joined labels + metadata", merged, "genome_id", len(clean_amr),
    note=f"{len(clean_meta) - len(merged)} E. coli metadata rows had no label (expected, we only need labelled ones)")

print("merged:", merged.shape)
print(merged["label"].value_counts().to_string())

# Notebook cell 25
length_min, length_max = 3_000_000, 8_000_000   # E. coli is roughly 5 Mb
contigs_max = 500
N50_min = 10_000
contam_max = 10.0      # percent
complete_min = 90.0    # percent

qc_cols = ["genome_status", "genome_length", "contigs", "contig_n50",
           "genome_quality", "checkm_contamination", "checkm_completeness"]
print("share missing among labelled genomes:")
print(merged[qc_cols].isna().mean().round(3).to_string())

fig, ax = plt.subplots(2, 3, figsize=(13, 6.5))
ax = ax.ravel()

ax[0].hist(merged["genome_length"].dropna() / 1e6, bins=80, color="#4c78a8")
ax[0].axvline(length_min / 1e6, color="red", ls="--"); ax[0].axvline(length_max / 1e6, color="red", ls="--")
ax[0].set_title("genome length"); ax[0].set_xlabel("Mb")

ax[1].hist(np.log10(merged["contigs"].dropna()), bins=60, color="#4c78a8")
ax[1].axvline(np.log10(contigs_max), color="red", ls="--")
ax[1].set_title("number of contigs"); ax[1].set_xlabel("log10(contigs)")

ax[2].hist(np.log10(merged["contig_n50"].dropna()), bins=60, color="#4c78a8")
ax[2].axvline(np.log10(N50_min), color="red", ls="--")
ax[2].set_title("contig N50"); ax[2].set_xlabel("log10(bp)")

ax[3].hist(merged["checkm_contamination"].dropna(), bins=60, color="#4c78a8")
ax[3].axvline(contam_max, color="red", ls="--")
ax[3].set_title("CheckM contamination"); ax[3].set_xlabel("%")

ax[4].hist(merged["checkm_completeness"].dropna(), bins=60, color="#4c78a8")
ax[4].axvline(complete_min, color="red", ls="--")
ax[4].set_title("CheckM completeness"); ax[4].set_xlabel("%")

merged["genome_status"].value_counts(dropna=False).plot.bar(ax=ax[5], color="#4c78a8")
ax[5].set_title("genome status"); ax[5].set_xlabel("")

for x in ax:
    x.set_ylabel("genomes")
plt.suptitle("Labelled genomes before Quality Control (red dashed line = proposed threshold)")
plt.tight_layout()
plt.savefig(fig_dir / "qc_distributions.png", dpi=150)
plt.show()

# Notebook cell 27
qc_rules = [
    ("genome status is WGS or Complete",
     lambda d: d["genome_status"].isin(["WGS", "Complete"]),
     "drops plasmid and deprecated records"),
    (f"length between {length_min/1e6:.0f} and {length_max/1e6:.0f} Mb (missing fails)",
     lambda d: d["genome_length"].between(length_min, length_max),
     "E. coli is about 5 Mb, outside this is a fragment or over-assembly"),
    (f"at most {contigs_max} contigs (missing fails)",
     lambda d: d["contigs"] <= contigs_max,
     "very fragmented assemblies give unreliable k-mer sketches"),
    (f"contig N50 at least {N50_min:,} bp (missing passes)",
     lambda d: d["contig_n50"].isna() | (d["contig_n50"] >= N50_min),
     "assembly continuity"),
    ("genome quality flag is not Poor (missing passes)",
     lambda d: d["genome_quality"].ne("Poor"),
     "BV-BRC's own quality flag"),
    (f"CheckM contamination at most {contam_max:.0f}% (missing passes)",
     lambda d: d["checkm_contamination"].isna() | (d["checkm_contamination"] <= contam_max),
     "mixed cultures"),
    (f"CheckM completeness at least {complete_min:.0f}% (missing passes)",
     lambda d: d["checkm_completeness"].isna() | (d["checkm_completeness"] >= complete_min),
     "partial assemblies"),
]

q = merged.copy()
for name, rule, why in qc_rules:
    before = len(q)
    q = q[rule(q)]
    log("qc: " + name, q, "genome_id", before, note=why)

removed = merged[~merged["genome_id"].isin(q["genome_id"])]
print("removed by QC:", len(removed))
print(removed["label"].value_counts().to_string())
print(f"\nsusceptible share before QC: {(merged['label'] == 'Susceptible').mean():.1%}"
      f" | after QC: {(q['label'] == 'Susceptible').mean():.1%}")

# Notebook cell 28
qc_rules = [
    ("genome status is WGS or Complete",
     lambda d: d["genome_status"].isin(["WGS", "Complete"]),
     "drops plasmid and deprecated records"),
    (f"length between {length_min/1e6:.0f} and {length_max/1e6:.0f} Mb (missing fails)",
     lambda d: d["genome_length"].between(length_min, length_max),
     "E. coli is about 5 Mb, outside this is a fragment or over-assembly"),
    (f"at most {contigs_max} contigs (missing fails)",
     lambda d: d["contigs"] <= contigs_max,
     "very fragmented assemblies give unreliable k-mer sketches"),
    (f"contig N50 at least {N50_min:,} bp (missing passes)",
     lambda d: d["contig_n50"].isna() | (d["contig_n50"] >= N50_min),
     "assembly continuity"),
    ("genome quality flag is not Poor (missing passes)",
     lambda d: d["genome_quality"].ne("Poor"),
     "BV-BRC's own quality flag"),
    (f"CheckM contamination at most {contam_max:.0f}% (missing passes)",
     lambda d: d["checkm_contamination"].isna() | (d["checkm_contamination"] <= contam_max),
     "mixed cultures"),
    (f"CheckM completeness at least {complete_min:.0f}% (missing passes)",
     lambda d: d["checkm_completeness"].isna() | (d["checkm_completeness"] >= complete_min),
     "partial assemblies"),
]

q = merged.copy()
for name, rule, why in qc_rules:
    before = len(q)
    q = q[rule(q)]
    log("qc: " + name, q, "genome_id", before, note=why)

removed = merged[~merged["genome_id"].isin(q["genome_id"])]
print("removed by QC:", len(removed))
print(removed["label"].value_counts().to_string())
print(f"\nsusceptible share before QC: {(merged['label'] == 'Susceptible').mean():.1%}"
      f" | after QC: {(q['label'] == 'Susceptible').mean():.1%}")

# Notebook cell 30
has_bs = q["biosample"].notna()
per_bs = q[has_bs].groupby("biosample").size()
print("genomes without a BioSample accession:", int((~has_bs).sum()))
print("BioSamples with more than one genome record:", int((per_bs > 1).sum()),
      "| extra records they contribute:", int((per_bs[per_bs > 1] - 1).sum()))

# 1) BioSamples whose records disagree on the label
bs_labels = q[has_bs].groupby("biosample")["label"].nunique()
conflict_bs = bs_labels[bs_labels > 1].index
before = len(q)
q = q[q["biosample"].isna() | ~q["biosample"].isin(conflict_bs)]
log("dedup: dropped BioSamples with conflicting labels", q, "genome_id", before,
    note=f"conflicting BioSamples: {len(conflict_bs)}")

# 2) one genome per BioSample, NaN BioSamples untouched
before = len(q)
has_bs = q["biosample"].notna()
kept = q[has_bs].sort_values(["biosample", "genome_id"]).drop_duplicates("biosample", keep="first")
cohort = pd.concat([kept, q[~has_bs]], ignore_index=True)
log("dedup: one genome per BioSample", cohort, "genome_id", before,
    note=f"kept lowest genome_id; genomes without BioSample kept: {int((~has_bs).sum())}")

print("\ncohort after de-duplication:", len(cohort))
print(cohort["label"].value_counts().to_string())

# Notebook cell 32
# Note:
# Worth noticing: in the real data susceptible is the majority class, and resistant is the natural minority.
# Our study flips that on purpose. We treat susceptible as the positive class and make it rare by undersampling inside the training folds only.
# So the imbalance in our experiments is something we create, and the test sets keep the natural distribution.

def rate_table(df, by, min_n=1):
    """n genomes and % susceptible for each group."""
    t = df.groupby(by)["label"].agg(n="size", n_susceptible=lambda s: int((s == "Susceptible").sum()))
    t["pct_susceptible"] = (100 * t["n_susceptible"] / t["n"]).round(1)
    return t[t["n"] >= min_n].sort_values("n", ascending=False)

counts = cohort["label"].value_counts()
n_s, n_r, n_all = int(counts["Susceptible"]), int(counts["Resistant"]), len(cohort)
print(f"cohort: {n_all} genomes | susceptible {n_s} ({100*n_s/n_all:.1f}%) | resistant {n_r} ({100*n_r/n_all:.1f}%)")

fig, ax = plt.subplots(figsize=(4.5, 3.5))
ax.bar(["Susceptible", "Resistant"], [n_s, n_r], color=["#4c78a8", "#e45756"])
for i, v in enumerate([n_s, n_r]):
    ax.text(i, v, f"{v}\n({100*v/n_all:.1f}%)", ha="center", va="bottom")
ax.set_ylabel("genomes"); ax.set_title("Natural class balance"); ax.set_ylim(0, max(n_s, n_r) * 1.2)
plt.tight_layout(); plt.savefig(fig_dir / "class_balance.png", dpi=150); plt.show()

# Notebook cell 33
print("by lab method:");           display(rate_table(cohort, "lab_method"))
print("by testing standard:");     display(rate_table(cohort, "standard"))
print("by number of tests per genome:"); display(rate_table(cohort, "n_tests"))

# Notebook cell 35
yr = cohort.dropna(subset=["year"]).copy()
yr["year"] = yr["year"].astype(int)
by_year = rate_table(yr, "year").sort_index()
print("genomes with a collection year:", len(yr), "of", len(cohort))

fig, ax = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
ax[0].bar(by_year.index, by_year["n"], color="#4c78a8"); ax[0].set_ylabel("genomes")
big = by_year[by_year["n"] >= 20]
ax[1].plot(big.index, big["pct_susceptible"], marker="o", color="#e45756")
ax[1].set_ylabel("% susceptible"); ax[1].set_xlabel("collection year (years with 20+ genomes)")
ax[0].set_title("Cohort over time")
plt.tight_layout(); plt.savefig(fig_dir / "by_year.png", dpi=150); plt.show()

# Notebook cell 36
print("genomes with no country:", int(cohort["country"].isna().sum()))
by_country = rate_table(cohort, "country", min_n=30).head(12)
display(by_country)

fig, ax = plt.subplots(figsize=(7, 4.5))
by_country["pct_susceptible"][::-1].plot.barh(ax=ax, color="#4c78a8")
for i, (pct, n) in enumerate(zip(by_country["pct_susceptible"][::-1], by_country["n"][::-1])):
    ax.text(pct + 0.5, i, f"n={n}", va="center", fontsize=8)
ax.set_xlabel("% susceptible"); ax.set_ylabel(""); ax.set_xlim(0, 110)
ax.set_title("Countries with 30+ genomes")
plt.tight_layout(); plt.savefig(fig_dir / "by_country.png", dpi=150); plt.show()

# Notebook cell 38
known_st = cohort["st"].notna()
st_counts = cohort["st"].value_counts()
print(f"sequence type known for {known_st.mean():.1%} of the cohort ({int((~known_st).sum())} genomes unknown)")
print("distinct STs:", len(st_counts), "| STs with a single genome:", int((st_counts == 1).sum()))
print(f"largest ST holds {100 * st_counts.iloc[0] / n_all:.1f}% of the cohort, "
      f"top 5 hold {100 * st_counts.iloc[:5].sum() / n_all:.1f}%")

top_st = rate_table(cohort[known_st], "st").head(15)
display(top_st)

fig, ax = plt.subplots(figsize=(8, 4.5))
top_st["pct_susceptible"][::-1].plot.barh(ax=ax, color="#4c78a8")
for i, (pct, n) in enumerate(zip(top_st["pct_susceptible"][::-1], top_st["n"][::-1])):
    ax.text(pct + 0.5, i, f"n={n}", va="center", fontsize=8)
ax.set_xlabel("% susceptible"); ax.set_ylabel("sequence type"); ax.set_xlim(0, 110)
ax.set_title("15 most common sequence types")
plt.tight_layout(); plt.savefig(fig_dir / "by_st.png", dpi=150); plt.show()

# Notebook cell 39
fig, ax = plt.subplots(1, 3, figsize=(12, 3.8))
order = ["Susceptible", "Resistant"]
for x, (col, title, log_y) in zip(ax, [("genome_length", "genome length (Mb)", False),
                                       ("contigs", "contigs (log scale)", True),
                                       ("contig_n50", "contig N50 (log scale)", True)]):
    data = [(cohort.loc[cohort["label"] == lab, col].dropna() / (1e6 if col == "genome_length" else 1)) for lab in order]
    x.boxplot(data, tick_labels=order, showfliers=False)
    if log_y:
        x.set_yscale("log")
    x.set_title(title)
plt.tight_layout(); plt.savefig(fig_dir / "quality_by_label.png", dpi=150); plt.show()

print("medians by label:")
print(cohort.groupby("label")[["genome_length", "contigs", "contig_n50"]].median().round(0).to_string())

# Notebook cell 41
train_frac = 0.8
targets = [0.50, 0.20, 0.10, 0.05]

cap = {p: int(min(train_frac * n_r / (1 - p), train_frac * n_s / p)) for p in targets}
common_n = min(cap.values())

rows = []
for p in targets:
    s = round(p * common_n)
    rows.append({"target % susceptible": int(p * 100),
                 "max training size at this share": cap[p],
                 "susceptible at common size": s,
                 "resistant at common size": common_n - s})
feas = pd.DataFrame(rows)
display(feas)
print(f"common training size that works for all four shares: about {common_n}")
print("(this is a random-split estimate; lineage-aware folds are uneven, so we re-check in notebook 03)")

# Notebook cell 44
funnel_df = pd.DataFrame(funnel)
display(funnel_df)

cohort = cohort.sort_values("genome_id").reset_index(drop=True)
mlst_known = cohort["st"].notna()

cohort.to_csv(out_dir / "clean_dataset.csv", index=False)
cohort[["genome_id"]].to_csv(out_dir / "genome_ids_to_download.csv", index=False)
funnel_df.to_csv(out_dir / "funnel.csv", index=False)
funnel_df[funnel_df["stage"].str.startswith("qc:")][["stage", "n_genomes", "removed", "note"]] \
    .to_csv(out_dir / "qc_thresholds.csv", index=False)

pd.DataFrame([{
    "N_total": len(cohort),
    "N_susceptible": int((cohort["label"] == "Susceptible").sum()),
    "N_resistant": int((cohort["label"] == "Resistant").sum()),
    "pct_susceptible": round(100 * (cohort["label"] == "Susceptible").mean(), 2),
    "st_known_pct": round(100 * mlst_known.mean(), 2),
    "distinct_st": int(cohort["st"].nunique()),
}]).to_csv(out_dir / "cohort_summary.csv", index=False)

print("saved to", out_dir)
for p in sorted(out_dir.glob("*.csv")):
    print("  ", p.name)
