# Graph-enhanced literature screening

Code for the article *Integrating Citation and Semantic Relations for Literature Screening: When Do Graph Neural Networks Help?* ([citation and DOI to be added on publication]).

The workflow predicts the relevance of candidate articles in a systematic review from two sources of
information: Sentence-BERT (SBERT) representations of the title and/or abstract of each article, and
the relationships between articles (citation and semantic-similarity links), learned with GraphSAGE.
The repository contains the code for building the three corpora and their graphs, for training and
evaluating all models on 25 cross-validation splits, and for producing every table and figure of the
article.

Case Studies 2 and 3 are built from the public SYNERGY+ dataset (https://doi.org/10.34894/DDCVCV);
the seed papers of both case studies are included in this repository. The Case Study 1 dataset is
available from the corresponding author on reasonable request.

## Repository layout

The directory layout reproduces the working directory used in the study; all scripts locate files
relative to the repository root.

| Directory | Content |
|---|---|
| `case_study_synergy/code/` | Building the SYNERGY+ corpora (Case Studies 2 and 3): records, exclusions, abstracts, splits, original-text versions |
| `case_study_viguie/code/` | Seeds, candidate pool and splits of Case Study 3 |
| `data_v2/code/`, `abstract_fill_case1/code/`, `seed_tiab_ranking/code/` | Case Study 1 data, missing abstracts and semantic ranking |
| `graph_knn/code/` | Citation and semantic (k-nearest-neighbour) graphs and their statistics |
| `experiments_v2/` | Features, all models, evaluation, tables and figures |
| `literature_review/experiments/experiment_common.py` | Shared helpers used by the data-building scripts |

### Case study names in the code

| Code | Article |
|---|---|
| `case1` | Case Study 1: mobile phone app data in urban studies (constructed by the authors) |
| `case2orig` | Case Study 2: psychotherapy and suicidal ideation and suicide attempts (SYNERGY+ `van_Ballegooijen_2024`) |
| `case3orig` | Case Study 3: climate change adaptation and energy demand (SYNERGY+ `Viguie_2020`) |

The suffix `orig` denotes the versions that use only the abstracts distributed in SYNERGY+; these
are the versions analysed in the article. The versions without the suffix (`case2`, `case3`) add
abstracts retrieved from other sources and were not used in the article. Both versions share the same
candidates, labels, seeds, splits and citation edges.

## Environments

Python 3.14. Two environments are used because the SPECTER2 adapter requires an earlier version of
`transformers`:

```bash
python -m venv ~/venvs/soss-ra      && ~/venvs/soss-ra/bin/pip install -r requirements.txt
python -m venv ~/venvs/soss-specter && ~/venvs/soss-specter/bin/pip install -r requirements-specter2.txt
```

The shell scripts use these locations by default; other locations can be set with the environment
variables `PY_MAIN` and `PY_SPECTER`. GNNs and fine-tuned SBERT run on a CPU, CUDA GPU or Apple MPS.

### Model weights

The scripts load models offline from `model_cache/hub` in the repository root. Download the
revisions used in the study once:

```python
from huggingface_hub import snapshot_download
for repo, rev in [('sentence-transformers/all-MiniLM-L6-v2', '1110a243fdf4706b3f48f1d95db1a4f5529b4d41'),
                  ('allenai/specter2_base', '3447645e1def9117997203454fa4495937bfbd83'),
                  ('allenai/specter2', '2081559630a80fc5851d8f798a05ba81e9468089'),   # proximity adapter
                  ('Qwen/Qwen2.5-0.5B-Instruct', '7ae557604adf67be50417f59c2c2f167def9a775')]:
    snapshot_download(repo, revision=rev, cache_dir='model_cache/hub')
```

## Reproducing the analysis

### 1. Corpora

**Case Studies 2 and 3.** Download SYNERGY+ v3.0 (https://doi.org/10.34894/DDCVCV), then, for each
review:

```bash
python case_study_synergy/code/fetch_abstracts.py <raw SYNERGY+ dir> <output dir>      # abstracts for the non-orig versions
python case_study_synergy/code/build_synergy_case.py <SYNERGY key> <raw dir> <output dir> <retrieved_abstracts.json> <manual_checks.json>
python case_study_synergy/code/prepare_case2.py        # Case Study 2: seeds, candidate pool, 25 splits
python case_study_viguie/code/prepare_case3.py         # Case Study 3: seeds, candidate pool, 25 splits
python case_study_synergy/code/build_original_text.py case2
python case_study_synergy/code/build_original_text.py case3
```

`manual_checks_*.json` list the records verified by hand as non-English and the texts that are not
abstracts. The seed papers are given in `case_study_synergy/seeds/seeds_van_Ballegooijen_2024.csv`
(Case Study 2: the trials included both in Meerwijk et al., 2016, and in the review) and derived by
`prepare_case3.py` from `case_study_viguie/prior_review_references.json` (Case Study 3: the studies
cited by the five earlier reviews named by Viguié et al. that the map included).

**Case Study 1.** The records were exported from Web of Science, Scopus, Google Scholar and Semantic
Scholar and cannot be redistributed; the dataset is available from the corresponding author on
reasonable request. `data_v2/code/build_case1_v2.py` documents how the dataset was assembled, and
`seed_tiab_ranking/code/run_seed_tiab.py` how the seed papers were encoded.

### 2. Features and graphs

```bash
cd experiments_v2
python prepare_features.py case2orig                    # SBERT embeddings and semantic ranking
python ../graph_knn/code/build_graphs_synergy.py case2orig   # citation, semantic (k = 5, 10, 20) and combined graphs
$PY_SPECTER embed_specter2.py case2orig
$PY_SPECTER embed_specter2_seeds.py case2orig
```

and likewise for `case3orig`; the Case Study 1 graphs are built by `graph_knn/code/build_graphs_case1.py`.

### 3. Models

```bash
bash run_all.sh case1                  # Case Study 1: all models
bash run_orig.sh case2orig             # Case Studies 2 and 3: all models except fine-tuned SBERT
bash run_orig.sh case3orig
python run_finetune_sbert.py case2orig
python run_finetune_sbert.py case3orig
bash run_lc_all_models.sh case1 case2orig case3orig   # learning curves of the remaining models
```

Every script writes one JSON file per model and split to `experiments_v2/results/<case>/<model>/`
and skips splits that are already finished, so an interrupted run can be restarted. Hyperparameters
are selected on the validation fold of each split; test labels are used only for evaluation.

The scripts also run supplementary analyses that are not reported in the article (protocol B,
TF–IDF and bibliographic-coupling graphs, class-weighted logistic regression and SPECTER2 semantic
ranking).

### 4. Tables and figures

```bash
python make_combined.py orig v2        # Tables 1-3, S1-S5 and all figures -> outputs/overleaf_orig_v2/
python make_flow.py <output.pdf>       # record flow of the three candidate pools
```

## Main scripts

| Script | Purpose |
|---|---|
| `common.py` | Data loading, metrics (AUC, AP, WSS, TNR at 95% recall, Brier, log loss, calibration), Platt scaling |
| `run_linear.py` | SBERT + LR, TF–IDF + LR, TF–IDF + SVM, SPECTER2 + LR |
| `run_gnn.py` | GraphSAGE, GCN and GAT on any graph, including the no-edge variant (SBERT + MLP) |
| `run_label_propagation.py` | Label spreading over a graph, without text |
| `run_finetune_sbert.py` | Fine-tuned SBERT |
| `run_llm.py` | Zero-shot Qwen2.5-0.5B-Instruct (prompts in the script and in the appendix of the article) |
| `run_learning_curve.py` | Training on 5, 10, 20 and 40% of the candidate pool |
| `run_seed_sensitivity.py` | Semantic ranking with subsets of the seed papers |
| `make_outputs.py`, `make_figures.py`, `plot_thresholds.py`, `make_combined.py` | Paired comparisons (corrected resampled t-test), tables and figures |

## Licence

MIT (see `LICENSE`).

## Citation

Li, F., Wu, M., Sinclair, M., & Li, L. (2026). Integrating Citation and Semantic Relations for Literature Screening: When Do Graph Neural Networks Help? *Scientific Reports* [DOI to be added on publication].
