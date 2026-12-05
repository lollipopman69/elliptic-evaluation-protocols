# Elliptic evaluation protocols

Code and results for our MAT review paper: *How Much Does the Evaluation Protocol Matter? A Review of Elliptic Bitcoin Dataset Studies (2022 to 2025) and a Small Experiment with Random, Time-Based and Strict Splits* (Mohammad Zayd and Fayiz Sulaiman, MAHE Dubai, 2026).

The experiment trains Random Forest, XGBoost and a 2-layer GCN on the Elliptic Bitcoin dataset under three evaluation protocols and measures how much the protocol changes the results.

## Protocols
- **random**: stratified 60/20/20 split of the labelled transactions
- **chrono**: train on time steps 1-29, validate on 30-34, test on 35-49
- **strict**: same as chrono, but features are re-standardised with train-period statistics only, and the GCN is trained on the train-period graph only (validated on the graph up to step 34, tested on the full graph)

Other factors: features LF (93 local) or AF (all 165), and unlabelled handling `ignore`, `drop_graph` (GCN only) or `as_licit`. 10 seeds, 420 runs in total.

## Data
The dataset is not included. Download it from Kaggle (`ellipticco/elliptic-data-set`). You need these three files (sub-folders are searched automatically):
`elliptic_txs_features.csv`, `elliptic_txs_classes.csv`, `elliptic_txs_edgelist.csv`

## How to run
```
pip install -r requirements.txt

# quick test on tiny synthetic data (no download)
python elliptic_protocols.py --synthetic --quick

# real run
python elliptic_protocols.py --data_dir /path/to/elliptic --out_dir results --seeds 10
```
Google Colab (T4 GPU):
```
!pip -q install xgboost kagglehub
import kagglehub; path = kagglehub.dataset_download("ellipticco/elliptic-data-set"); print(path)
!python elliptic_protocols.py --data_dir {path} --out_dir results --seeds 10
```
The script saves after every configuration. If it stops, run the same command again and finished configurations are skipped.
`--summarize_only` rebuilds the summary tables and figures from `results_long.csv`.

## Results folder
- `results_long.csv`: one row per run (protocol, model, features, unlabelled handling, seed)
- `per_step.csv`: illicit-class F1 per test time step
- `summary.csv`: mean and std per configuration
- `rank_table.csv`: model ranking per protocol (RQ3)
- `protocol_gap.csv`: random minus chrono F1 with bootstrap 95% CI (RQ2)
- `pairwise_tests.csv`: paired Wilcoxon tests between models
- `fig_protocols.png`, `fig_per_step.png`: figures used in the paper
- `review_table_draft.csv`: draft literature table

## Known limitations
- The GCN is a plain 2-layer GCN with fixed hyperparameters, nothing was tuned.
- Leakage from the address-level features of the dataset cannot be fixed with the public files.
- Chrono uses steps 1-29 for training (not 1-34) so that there is a validation set.

## Citation
Zayd, M. and Sulaiman, F. (2026). How Much Does the Evaluation Protocol Matter? A Review of Elliptic Bitcoin Dataset Studies (2022 to 2025) and a Small Experiment with Random, Time-Based and Strict Splits. MAHE Dubai.
