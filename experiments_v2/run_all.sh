#!/bin/bash
# Runs every experiment for one case study, in dependency order. Finished folds are skipped,
# so the script can simply be started again after an interruption.
#   bash run_all.sh case1|case2|case3
# Python environments (override if they live elsewhere):
#   PY_MAIN     main environment     (default: ~/venvs/soss-ra/bin/python)
#   PY_SPECTER  SPECTER2 environment (default: ~/venvs/soss-specter/bin/python)
# Example (GPU server, all three cases one after another):
#   cd SOSS-RA/experiments_v2 && nohup bash -c 'for c in case1 case2 case3; do bash run_all.sh $c; done' > logs/all.log 2>&1 &
set -u
CASE=$1
cd "$(dirname "$0")"
mkdir -p logs
P=${PY_MAIN:-~/venvs/soss-ra/bin/python}
PS=${PY_SPECTER:-~/venvs/soss-specter/bin/python}
step() { echo; echo "=== $(date '+%Y-%m-%d %H:%M:%S') [$CASE] $*"; }
fail() { echo "FAILED [$CASE]: $*"; }
$P -c "import torch; print('torch', torch.__version__, '| CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"

if [ "$CASE" != "case1" ]; then   # Case Study 1 features and graphs are part of data_v2 / graph_knn/results/case1
  step "1 SBERT features and SBERT seed ranking"
  $P -u prepare_features.py $CASE || { fail features; exit 1; }
  step "2 graphs (citation, kNN k=5/10/20, combined) and extra graphs (TF-IDF kNN, bibliographic coupling)"
  $P -u ../graph_knn/code/build_graphs_synergy.py $CASE || { fail graphs; exit 1; }
  $P -u ../graph_knn/code/build_extra_graphs.py $CASE || fail extra_graphs
  step "3 SPECTER2 features (separate environment)"
  $PS -u embed_specter2.py $CASE || fail specter2
  $PS -u embed_specter2_seeds.py $CASE || fail specter2_seeds
fi
step "4 linear models, label propagation, SPECTER2 ranking, small language model"
$P -u run_linear.py $CASE sbert_lr sbert_lr_weighted tfidf_lr tfidf_svm specter2_lr || fail linear
$P -u run_label_propagation.py $CASE citation semantic_k10 combined_k10 tfidf_k10 bc3 || fail label_propagation
$P -u run_specter2_ranking.py $CASE || fail specter2_ranking
$P -u run_llm.py $CASE || fail llm
step "5 graph neural networks (GraphSAGE on every graph; GCN and GAT with and without edges)"
for g in combined_k10 none citation semantic_k10 combined_k5 combined_k20 tfidf_k10 bc3; do
  $P -u run_gnn.py $CASE sage $g || fail "sage $g"
done
for a in gcn gat; do for g in combined_k10 none; do $P -u run_gnn.py $CASE $a $g || fail "$a $g"; done; done
step "6 fine-tuned SBERT"
$P -u run_finetune_sbert.py $CASE || fail finetune
step "7 learning curves"
for fr in 0.05 0.10 0.20 0.40; do
  for m in sbert_lr label_propagation_combined_k10 gnn_sage_none gnn_sage_combined_k10; do
    $P -u run_learning_curve.py $CASE $m $fr || fail "lc $m $fr"
  done
done
$P run_learning_curve.py $CASE summary || fail lc_summary
step "8 main table"
$P make_main_table.py $CASE || fail main_table
step "9 protocol B (supplementary): seeds as fixed positive training examples"
$P -u run_protocol_b.py $CASE || fail protocol_b
step "10 seed sensitivity, all tables and figures (outputs/$CASE), threshold curves"
$P -u run_seed_sensitivity.py $CASE || fail seed_sensitivity
$P -u make_outputs.py $CASE || fail outputs
$P plot_thresholds.py > /dev/null || fail threshold_curves
echo; echo "=== done [$CASE] $(date)"
