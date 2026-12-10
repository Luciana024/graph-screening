#!/bin/bash
# Original-text versions (case2orig, case3orig): the same experiments as run_all.sh steps 4-10
# (features, graphs and SPECTER2 already built). Fine-tuned SBERT is run separately. Finished folds are skipped.
#   bash run_orig.sh case3orig
set -u
CASE=$1
cd "$(dirname "$0")"
P=${PY_MAIN:-~/venvs/soss-ra/bin/python}
step() { echo; echo "=== $(date '+%Y-%m-%d %H:%M:%S') [$CASE] $*"; }
fail() { echo "FAILED [$CASE]: $*"; }
step "4 linear models, label propagation, small language model"
$P -u run_linear.py $CASE sbert_lr sbert_lr_weighted tfidf_lr tfidf_svm specter2_lr || fail linear
$P -u run_label_propagation.py $CASE citation semantic_k10 combined_k10 tfidf_k10 bc3 || fail label_propagation
$P -u run_llm.py $CASE || fail llm
step "5 graph neural networks"
for g in combined_k10 none citation semantic_k10 combined_k5 combined_k20 tfidf_k10 bc3; do
  $P -u run_gnn.py $CASE sage $g || fail "sage $g"
done
for a in gcn gat; do for g in combined_k10 none; do $P -u run_gnn.py $CASE $a $g || fail "$a $g"; done; done
step "7 learning curves"
for fr in 0.05 0.10 0.20 0.40; do
  for m in sbert_lr label_propagation_combined_k10 gnn_sage_none gnn_sage_combined_k10; do
    $P -u run_learning_curve.py $CASE $m $fr || fail "lc $m $fr"
  done
done
$P run_learning_curve.py $CASE summary || fail lc_summary
step "9 protocol B"
$P -u run_protocol_b.py $CASE || fail protocol_b
step "10 seed sensitivity"
$P -u run_seed_sensitivity.py $CASE || fail seed_sensitivity
echo; echo "=== done [$CASE] $(date)"
