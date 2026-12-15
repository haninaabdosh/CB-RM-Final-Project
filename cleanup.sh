#!/usr/bin/env bash
# Bulk file removals for the CB-RM-Final-Project cleanup.
# Run from the repo root, on the cleanup branch, after copying in the 4 replacement files.
set -euo pipefail

git rev-parse --is-inside-work-tree >/dev/null 2>&1 || { echo "Not a git repo."; exit 1; }
branch=$(git rev-parse --abbrev-ref HEAD)
if [ "$branch" = "main" ]; then
  echo "You are on main. Switch to the cleanup branch first:"
  echo "   git checkout -b cleanup/fix-pipeline"
  exit 1
fi
echo "Branch: $branch"

rm_if () { git ls-files --error-unmatch "$1" >/dev/null 2>&1 && git rm -q -r "$1" && echo "   removed $1" || echo "   (already gone) $1"; }

echo "==> 1/4  duplicate README"
rm_if README.MD

echo "==> 2/4  superseded scripts"
for f in run_experiments.py make_results.py make_folds.py build_feature_matrix.py extract_amr_features.py; do rm_if "$f"; done

echo "==> 3/4  superseded data"
for d in processed_data/folds_original figures results/amrfinder_pilot results/amrfinder_pilot_20 results/mash_test processed_data/test_amr_features.csv; do rm_if "$d"; done

echo "==> 4/4  untrack files .gitignore already covers (kept on disk)"
for d in raw_data/test_downloads results/amrfinder_full_4000/logs; do
  git ls-files --error-unmatch "$d" >/dev/null 2>&1 && git rm -q -r --cached "$d" && echo "   untracked $d" || echo "   (not tracked) $d"
done

echo "==> staging the replacement files"
git add data_cleaning.py requirements.txt .gitignore README.md

echo
echo "Done. Next: run ./verify.sh"
