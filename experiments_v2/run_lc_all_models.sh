#!/bin/bash
# Learning curves for the remaining supervised models (TF-IDF + LR, TF-IDF + SVM, SPECTER2 + LR, fine-tuned SBERT),
# original-abstract version (Case Study 1 is shared with the main analysis). Finished folds are skipped.
#   bash run_lc_all_models.sh case1 case2orig case3orig
set -u
cd "$(dirname "$0")"
P=${PY_MAIN:-~/venvs/soss-ra/bin/python}
for CASE in "$@"; do
  for m in tfidf_lr tfidf_svm specter2_lr; do for fr in 0.05 0.10 0.20 0.40; do
    $P -u run_learning_curve.py $CASE $m $fr || echo "FAILED $CASE $m $fr"
  done; done
done
for CASE in "$@"; do
  for fr in 0.05 0.10 0.20 0.40; do
    echo "=== $(date '+%F %T') $CASE finetuned_sbert $fr"
    $P -u run_learning_curve.py $CASE finetuned_sbert $fr || echo "FAILED $CASE finetuned_sbert $fr"
  done
  $P run_learning_curve.py $CASE summary || echo "FAILED summary $CASE"
done
echo "=== done $(date)"
