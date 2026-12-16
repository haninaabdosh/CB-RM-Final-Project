#!/usr/bin/env bash
# Verifies the cleanup: regenerates the cohort and checks it is unchanged.
set -uo pipefail
fail=0

echo "=== 1. back up the committed outputs ==="
mkdir -p /tmp/cb_before
for f in clean_dataset.csv cohort_summary.csv genome_ids_to_download.csv funnel.csv qc_thresholds.csv; do
  git show HEAD:processed_data/$f > /tmp/cb_before/$f 2>/dev/null && echo "   saved $f"
done

echo "=== 2. run the fixed cleaning script ==="
python data_cleaning.py > /tmp/cb_run.log 2>&1
code=$?
echo "   exit code: $code"
[ $code -ne 0 ] && { echo "   FAILED - see /tmp/cb_run.log"; tail -5 /tmp/cb_run.log; exit 1; }

echo "=== 3. the cohort must be IDENTICAL ==="
for f in clean_dataset.csv cohort_summary.csv genome_ids_to_download.csv; do
  if cmp -s /tmp/cb_before/$f processed_data/$f; then echo "   IDENTICAL  $f"
  else echo "   *** CHANGED $f  <-- STOP, do not merge"; fail=1; fi
done

echo "=== 4. the audit log must LOSE its duplicates ==="
b=$(grep -c 'qc:' /tmp/cb_before/funnel.csv); a=$(grep -c 'qc:' processed_data/funnel.csv)
echo "   funnel.csv qc lines: $b -> $a   (expect 14 -> 7)"
[ "$a" = "7" ] || { echo "   *** expected 7"; fail=1; }

echo "=== 5. nothing references a deleted script ==="
for d in run_experiments make_results make_folds build_feature_matrix extract_amr_features; do
  hits=$(grep -rlE "\b$d\b" --include=*.py --exclude-dir=archive --exclude-dir=.git . 2>/dev/null | grep -v './experiments/run_experiments.py' || true)
  [ -n "$hits" ] && { echo "   *** $d.py still referenced by: $hits"; fail=1; }
done
echo "   checked"

echo "=== 6. every remaining script compiles ==="
for f in $(git ls-files '*.py'); do python -m py_compile "$f" 2>/dev/null || { echo "   *** syntax error: $f"; fail=1; }; done
echo "   $(git ls-files '*.py' | wc -l) scripts compile"

echo "=== 7. the zip data_cleaning.py needs is still tracked ==="
git ls-files --error-unmatch raw_data/BVBRC_genome.zip >/dev/null 2>&1 && echo "   tracked - good" || { echo "   *** MISSING"; fail=1; }

echo
if [ $fail -eq 0 ]; then
  git add processed_data/funnel.csv processed_data/qc_thresholds.csv
  git checkout -- processed_data/figures/ 2>/dev/null || true
  echo "ALL CHECKS PASSED - staged and safe to commit."
else
  echo "SOME CHECKS FAILED - do not merge."; exit 1
fi
