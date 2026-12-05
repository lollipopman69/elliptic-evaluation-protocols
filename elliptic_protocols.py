#!/usr/bin/env python3
"""
elliptic_protocols.py  -  complete, single-file experiment for the Elliptic review paper.

What it does
------------
Trains Random Forest, XGBoost and a 2-layer GCN on the Elliptic Bitcoin dataset under
three evaluation protocols and measures how much the protocol changes the results:

  random  : stratified random split of the labelled transactions (60/20/20 train/val/test)
  chrono  : chronological split  train = steps 1-29, val = steps 30-34, test = steps 35-49
            (the usual 34/15 split, with the last 5 training steps held out for validation)
  strict  : same as chrono, but leakage-controlled:
            (a) features re-standardised using TRAIN-PERIOD statistics only
            (b) the GCN is trained on the train-period graph only, validated on the graph up
                to step 34, and tested on the full graph (truly inductive)

Extra factors (RQ4: unlabeled transactions and graph information):
  features  LF = 93 local features only, AF = all 165 features (AF already contains 1-hop
            neighbourhood aggregates, i.e. graph information inside a "non-graph" model)
  unlabeled ignore     = unlabeled transactions not used for the loss (GCN: kept in the graph)
            drop_graph = (GCN only) unlabeled transactions removed from the graph
            as_licit   = unlabeled training-period transactions added to training as licit

Class imbalance is handled the same way for all models (balanced class weights).
Metrics are reported for the illicit class: precision, recall, F1, PR-AUC, ROC-AUC, MCC.

Usage
-----
  # smoke test on tiny synthetic data (no download needed)
  python elliptic_protocols.py --synthetic --quick

  # real run (folder containing elliptic_txs_features.csv, elliptic_txs_classes.csv,
  # elliptic_txs_edgelist.csv - sub-folders are searched automatically)
  python elliptic_protocols.py --data_dir /path/to/elliptic --out_dir results --seeds 10

  # Google Colab
  !pip -q install xgboost kagglehub
  import kagglehub; path = kagglehub.dataset_download("ellipticco/elliptic-data-set"); print(path)
  !python elliptic_protocols.py --data_dir {path} --out_dir results --seeds 10

The run saves after every configuration, so if Colab disconnects just run the same command
again: finished configurations are skipped (resume).

Outputs (in --out_dir)
  results_long.csv   one row per (protocol, model, features, unlabeled, seed)
  per_step.csv       illicit F1 per test time step (unlabeled == ignore only)
  summary.csv        mean/std per configuration
  rank_table.csv     model ranking per protocol (RQ3)
  protocol_gap.csv   random minus chrono difference per model with bootstrap 95% CI (RQ2)
  pairwise_tests.csv paired Wilcoxon tests between models (per protocol)
  fig_protocols.png, fig_per_step.png
"""
import argparse
import itertools
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (average_precision_score, f1_score, matthews_corrcoef,
                             precision_recall_curve, precision_recall_fscore_support,
                             roc_auc_score, accuracy_score)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import xgboost as xgb
import torch
import torch.nn as nn
import torch.nn.functional as F

warnings.filterwarnings("ignore")

TRAIN_MAX, VAL_MAX = 29, 34          # train: steps <= 29, val: 30-34, test: 35-49
N_LOCAL = 93                         # first 93 features (after the time step) are local
PROTOCOLS = ["random", "chrono", "strict"]
MODELS = ["RF", "XGB", "GCN"]
FEATURES = ["LF", "AF"]


# ----------------------------------------------------------------------------- data
def find_file(root, name):
    for dirpath, _, files in os.walk(root):
        if name in files:
            return os.path.join(dirpath, name)
    raise FileNotFoundError(f"{name} not found under {root}")


def load_elliptic(data_dir):
    feat = pd.read_csv(find_file(data_dir, "elliptic_txs_features.csv"), header=None)
    cls = pd.read_csv(find_file(data_dir, "elliptic_txs_classes.csv"))
    edges = pd.read_csv(find_file(data_dir, "elliptic_txs_edgelist.csv"))
    tx_ids = feat[0].values
    tm = feat[1].values.astype(int)
    X = feat.iloc[:, 2:].values.astype(np.float32)           # 165 features (time step dropped)
    cls = cls.set_index("txId").reindex(tx_ids)
    c = cls["class"].astype(str).values
    y = np.full(len(tx_ids), -1, dtype=np.int64)              # -1 = unlabeled
    y[c == "1"] = 1                                           # illicit
    y[c == "2"] = 0                                           # licit
    id2idx = pd.Series(np.arange(len(tx_ids)), index=tx_ids)
    s = id2idx.reindex(edges["txId1"].values).values
    d = id2idx.reindex(edges["txId2"].values).values
    ok = ~(np.isnan(s) | np.isnan(d))
    src, dst = s[ok].astype(np.int64), d[ok].astype(np.int64)
    print(f"loaded {len(y)} transactions, {X.shape[1]} features, {len(src)} edges | "
          f"illicit={int((y == 1).sum())} licit={int((y == 0).sum())} unlabeled={int((y == -1).sum())}")
    return dict(X=X, y=y, time=tm, src=src, dst=dst)


def make_synthetic(out_dir, seed=0, n_per_step=120):
    """Tiny fake dataset in the exact Elliptic file format, for smoke-testing the code only."""
    rng = np.random.RandomState(seed)
    os.makedirs(out_dir, exist_ok=True)
    steps = np.repeat(np.arange(1, 50), n_per_step)
    n = len(steps)
    ids = np.arange(1_000_000, 1_000_000 + n)
    labeled = rng.rand(n) < 0.3
    latent = rng.rand(n) < 0.08
    cls = np.where(labeled, np.where(latent, "1", "2"), "unknown")
    X = rng.randn(n, 165)
    strength = np.where(steps <= 43, 1.2, 0.3)
    X[latent, :10] += strength[latent, None]
    X = (X - X.mean(0)) / X.std(0)
    src, dst = [], []
    for t in range(1, 50):
        nodes = np.where(steps == t)[0]
        m = int(len(nodes) * 1.15)
        src += list(rng.choice(nodes, m))
        dst += list(rng.choice(nodes, m))
    feat = pd.DataFrame(np.column_stack([ids, steps, X]))
    feat[0] = feat[0].astype(np.int64)
    feat[1] = feat[1].astype(np.int64)
    feat.to_csv(os.path.join(out_dir, "elliptic_txs_features.csv"), header=False, index=False)
    pd.DataFrame({"txId": ids, "class": cls}).to_csv(
        os.path.join(out_dir, "elliptic_txs_classes.csv"), index=False)
    pd.DataFrame({"txId1": ids[src], "txId2": ids[dst]}).to_csv(
        os.path.join(out_dir, "elliptic_txs_edgelist.csv"), index=False)
    print(f"synthetic dataset written to {out_dir}")


# --------------------------------------------------------------------------- splits
def make_split(protocol, tm, y, seed):
    n = len(y)
    labeled = y >= 0
    if protocol == "random":
        idx = np.where(labeled)[0]
        tr_i, te_i = train_test_split(idx, test_size=0.2, stratify=y[idx], random_state=seed)
        tr_i, va_i = train_test_split(tr_i, test_size=0.25, stratify=y[tr_i], random_state=seed)
        tr, va, te = (np.zeros(n, bool) for _ in range(3))
        tr[tr_i], va[va_i], te[te_i] = True, True, True
        rng = np.random.RandomState(seed + 12345)
        unk_train = (~labeled) & (rng.rand(n) < 0.6)
        train_nodes = np.ones(n, bool)
        val_nodes = np.ones(n, bool)
    else:
        tr = labeled & (tm <= TRAIN_MAX)
        va = labeled & (tm > TRAIN_MAX) & (tm <= VAL_MAX)
        te = labeled & (tm > VAL_MAX)
        unk_train = (~labeled) & (tm <= TRAIN_MAX)
        train_nodes = tm <= TRAIN_MAX
        val_nodes = tm <= VAL_MAX
    return dict(tr=tr, va=va, te=te, unk_train=unk_train,
                train_nodes=train_nodes, val_nodes=val_nodes)


# ------------------------------------------------------------------------- metrics
def evaluate(y_true, prob, thr=0.5):
    pred = (prob >= thr).astype(int)
    p, r, f1, _ = precision_recall_fscore_support(y_true, pred, average="binary",
                                                  pos_label=1, zero_division=0)
    out = dict(precision=p, recall=r, f1=f1, mcc=matthews_corrcoef(y_true, pred),
               acc=accuracy_score(y_true, pred), pr_auc=average_precision_score(y_true, prob))
    try:
        out["roc_auc"] = roc_auc_score(y_true, prob)
    except ValueError:
        out["roc_auc"] = np.nan
    return out


def best_threshold(y_val, p_val):
    p, r, t = precision_recall_curve(y_val, p_val)
    if len(t) == 0:
        return 0.5
    f = 2 * p[:-1] * r[:-1] / np.clip(p[:-1] + r[:-1], 1e-12, None)
    return float(t[int(np.argmax(f))])


# --------------------------------------------------------------------------- models
def run_rf(Xtr, ytr, Xva, Xte, seed, args):
    clf = RandomForestClassifier(n_estimators=args.rf_trees, class_weight="balanced_subsample",
                                 n_jobs=-1, random_state=seed)
    clf.fit(Xtr, ytr)
    return clf.predict_proba(Xva)[:, 1], clf.predict_proba(Xte)[:, 1]


def run_xgb(Xtr, ytr, Xva, yva, Xte, seed, args):
    pos = max(int(ytr.sum()), 1)
    neg = len(ytr) - pos
    clf = xgb.XGBClassifier(n_estimators=args.xgb_rounds, max_depth=6, learning_rate=0.1,
                            subsample=0.8, colsample_bytree=0.8, scale_pos_weight=neg / pos,
                            eval_metric="aucpr", early_stopping_rounds=30, random_state=seed,
                            n_jobs=-1, tree_method="hist")
    clf.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
    return clf.predict_proba(Xva)[:, 1], clf.predict_proba(Xte)[:, 1]


class GCN(nn.Module):
    """Plain 2-layer GCN: A_hat relu(A_hat X W1) W2, A_hat = D^-1/2 (A+I) D^-1/2."""

    def __init__(self, d_in, d_hid, dropout):
        super().__init__()
        self.w1 = nn.Parameter(torch.empty(d_in, d_hid))
        self.b1 = nn.Parameter(torch.zeros(d_hid))
        self.w2 = nn.Parameter(torch.empty(d_hid, 2))
        self.b2 = nn.Parameter(torch.zeros(2))
        nn.init.xavier_uniform_(self.w1)
        nn.init.xavier_uniform_(self.w2)
        self.p = dropout

    def forward(self, x, adj):
        x = F.dropout(x, self.p, self.training)
        h = F.relu(torch.sparse.mm(adj, x @ self.w1) + self.b1)
        h = F.dropout(h, self.p, self.training)
        return torch.sparse.mm(adj, h @ self.w2) + self.b2


def build_adj(node_mask, src, dst, device):
    """Normalised adjacency of the subgraph induced by node_mask (edges symmetrised)."""
    node_idx = np.where(node_mask)[0]
    pos = -np.ones(len(node_mask), dtype=np.int64)
    pos[node_idx] = np.arange(len(node_idx))
    keep = node_mask[src] & node_mask[dst]
    s, d = pos[src[keep]], pos[dst[keep]]
    n = len(node_idx)
    A = sp.coo_matrix((np.ones(len(s), dtype=np.float32), (s, d)), shape=(n, n)).tocsr()
    A = A + A.T
    A.data[:] = 1.0
    A.setdiag(0)
    A.eliminate_zeros()
    A = A + sp.eye(n, dtype=np.float32, format="csr")
    dinv = 1.0 / np.sqrt(np.asarray(A.sum(1)).ravel())
    A = (sp.diags(dinv) @ A @ sp.diags(dinv)).tocoo()
    idx = torch.tensor(np.vstack([A.row, A.col]), dtype=torch.long)
    adj = torch.sparse_coo_tensor(idx, torch.tensor(A.data, dtype=torch.float32), (n, n))
    return adj.coalesce().to(device), node_idx, pos


def run_gcn(Xs, y_eff, y_true, sp_, tr, va, te, graphs, seed, args, device):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    def prep(g, mask):
        adj, node_idx, pos = g
        loc = pos[np.where(mask)[0]]
        assert (loc >= 0).all(), "labelled node missing from its graph"
        x = torch.tensor(Xs[node_idx], dtype=torch.float32, device=device)
        return adj, x, torch.tensor(loc, device=device)

    adj_tr, x_tr, loc_tr = prep(graphs["train"], tr)
    adj_va, x_va, loc_va = prep(graphs["val"], va)
    adj_te, x_te, loc_te = prep(graphs["test"], te)
    ytr = torch.tensor(y_eff[tr], dtype=torch.long, device=device)
    yva = y_true[va]
    pos_n = max(int(ytr.sum().item()), 1)
    w = torch.tensor([1.0, (len(ytr) - pos_n) / pos_n], dtype=torch.float32, device=device)
    model = GCN(Xs.shape[1], args.hidden, args.dropout).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.wd)
    best, best_state, bad = -1.0, None, 0
    for _ in range(args.epochs):
        model.train()
        opt.zero_grad()
        loss = F.cross_entropy(model(x_tr, adj_tr)[loc_tr], ytr, weight=w)
        loss.backward()
        opt.step()
        model.eval()
        with torch.no_grad():
            pv = F.softmax(model(x_va, adj_va)[loc_va], 1)[:, 1].cpu().numpy()
        score = average_precision_score(yva, pv)
        if score > best:
            best, bad = score, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= args.patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        pv = F.softmax(model(x_va, adj_va)[loc_va], 1)[:, 1].cpu().numpy()
        pt = F.softmax(model(x_te, adj_te)[loc_te], 1)[:, 1].cpu().numpy()
    return pv, pt


def get_graphs(protocol, unl, sp_, D, device, cache):
    labeled_only = unl == "drop_graph"
    strict = protocol == "strict"
    n = len(D["y"])
    kinds = {"train": "train", "val": "val", "test": "all"} if strict else \
            {"train": "all", "val": "all", "test": "all"}
    out = {}
    for role, kind in kinds.items():
        key = (kind, labeled_only, strict)
        if key not in cache:
            m = {"all": np.ones(n, bool), "train": sp_["train_nodes"], "val": sp_["val_nodes"]}[kind]
            if labeled_only:
                m = m & (D["y"] >= 0)
            cache[key] = build_adj(m, D["src"], D["dst"], device)
        out[role] = cache[key]
    return out


# ------------------------------------------------------------------------ one config
def run_one(protocol, model, feats, unl, seed, D, args, device, cache):
    t0 = time.time()
    X, y, tm = D["X"], D["y"], D["time"]
    sp_ = make_split(protocol, tm, y, seed)
    cols = slice(0, N_LOCAL) if feats == "LF" else slice(0, X.shape[1])
    Xf = X[:, cols]
    if protocol == "strict":      # re-standardise with train-period statistics only
        sc = StandardScaler().fit(Xf[sp_["train_nodes"]])
        Xf = sc.transform(Xf).astype(np.float32)
    y_eff = y.copy()
    tr = sp_["tr"].copy()
    if unl == "as_licit":
        y_eff[sp_["unk_train"]] = 0
        tr = tr | sp_["unk_train"]
    va, te = sp_["va"], sp_["te"]
    if model == "RF":
        pv, pt = run_rf(Xf[tr], y_eff[tr], Xf[va], Xf[te], seed, args)
    elif model == "XGB":
        pv, pt = run_xgb(Xf[tr], y_eff[tr], Xf[va], y[va], Xf[te], seed, args)
    else:
        graphs = get_graphs(protocol, unl, sp_, D, device, cache)
        pv, pt = run_gcn(Xf, y_eff, y, sp_, tr, va, te, graphs, seed, args, device)
    y_te, y_va = y[te], y[va]
    row = dict(protocol=protocol, model=model, features=feats, unlabeled=unl, seed=seed,
               n_train=int(tr.sum()), n_val=int(va.sum()), n_test=int(te.sum()),
               n_illicit_test=int(y_te.sum()))
    row.update(evaluate(y_te, pt, 0.5))
    thr = best_threshold(y_va, pv)
    row["thr_val"] = thr
    row["f1_valthr"] = evaluate(y_te, pt, thr)["f1"]
    row["seconds"] = round(time.time() - t0, 1)
    steps = []
    if unl == "ignore":
        te_time = tm[te]
        pred = (pt >= 0.5).astype(int)
        for s in np.unique(te_time):
            m = te_time == s
            if y_te[m].sum() == 0:
                continue
            steps.append(dict(protocol=protocol, model=model, features=feats, seed=seed,
                              step=int(s), n_illicit=int(y_te[m].sum()),
                              f1=f1_score(y_te[m], pred[m], zero_division=0)))
    return row, steps


# ----------------------------------------------------------------------- summaries
def summarize(out_dir):
    df = pd.read_csv(os.path.join(out_dir, "results_long.csv"))
    keys = ["protocol", "model", "features", "unlabeled"]
    mets = ["precision", "recall", "f1", "f1_valthr", "pr_auc", "roc_auc", "mcc"]
    g = df.groupby(keys)[mets]
    summ = g.mean().add_suffix("_mean").join(g.std().add_suffix("_std")).join(
        df.groupby(keys).size().rename("n_seeds")).reset_index()
    summ.to_csv(os.path.join(out_dir, "summary.csv"), index=False)

    # RQ3: ranking of models per protocol
    rows = []
    for (feats, unl), sub in summ.groupby(["features", "unlabeled"]):
        piv = sub.pivot(index="model", columns="protocol", values="f1_mean")
        if piv.shape[0] < 2:
            continue
        ranks = piv.rank(ascending=False, method="min")
        same = bool((ranks.nunique(axis=1) == 1).all()) if len(ranks.columns) > 1 else True
        for m in piv.index:
            r = {"features": feats, "unlabeled": unl, "model": m, "same_ranking_all_protocols": same}
            for p in piv.columns:
                r[f"f1_{p}"] = piv.loc[m, p]
                r[f"rank_{p}"] = int(ranks.loc[m, p])
            rows.append(r)
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, "rank_table.csv"), index=False)

    # RQ2: random minus chrono, bootstrap CI over seeds
    rng = np.random.RandomState(0)
    gap = []
    for (m, feats, unl), sub in df.groupby(["model", "features", "unlabeled"]):
        a = sub[sub.protocol == "random"]["f1"].values
        b = sub[sub.protocol == "chrono"]["f1"].values
        if len(a) < 2 or len(b) < 2:
            continue
        boots = [rng.choice(a, len(a)).mean() - rng.choice(b, len(b)).mean() for _ in range(2000)]
        gap.append(dict(model=m, features=feats, unlabeled=unl, f1_random=a.mean(), f1_chrono=b.mean(),
                        diff=a.mean() - b.mean(), ci_low=np.percentile(boots, 2.5),
                        ci_high=np.percentile(boots, 97.5)))
    pd.DataFrame(gap).to_csv(os.path.join(out_dir, "protocol_gap.csv"), index=False)

    # paired tests between models inside each protocol
    tests = []
    for (protocol, feats, unl), sub in df.groupby(["protocol", "features", "unlabeled"]):
        piv = sub.pivot_table(index="seed", columns="model", values="f1")
        for a, b in itertools.combinations(piv.columns, 2):
            d = (piv[a] - piv[b]).dropna()
            try:
                p = stats.wilcoxon(d).pvalue if len(d) > 1 and np.any(d != 0) else np.nan
            except ValueError:
                p = np.nan
            tests.append(dict(protocol=protocol, features=feats, unlabeled=unl, model_a=a, model_b=b,
                              mean_diff_f1=d.mean(), wilcoxon_p=p, n=len(d)))
    pd.DataFrame(tests).to_csv(os.path.join(out_dir, "pairwise_tests.csv"), index=False)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        base = summ[(summ.features == "AF") & (summ.unlabeled == "ignore")]
        fig, ax = plt.subplots(figsize=(7, 4))
        w = 0.25
        for i, p in enumerate([q for q in PROTOCOLS if q in set(base.protocol)]):
            s = base[base.protocol == p].set_index("model").reindex(MODELS).dropna(subset=["f1_mean"])
            ax.bar(np.arange(len(s)) + i * w, s.f1_mean, w, yerr=s.f1_std, capsize=3, label=p)
            ax.set_xticks(np.arange(len(s)) + w)
            ax.set_xticklabels(s.index)
        ax.set_ylabel("Illicit-class F1 (mean ± std over seeds)")
        ax.set_title("Effect of evaluation protocol (all features, unlabeled ignored)")
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "fig_protocols.png"), dpi=200)
        plt.close(fig)
        ps = os.path.join(out_dir, "per_step.csv")
        if os.path.exists(ps):
            st = pd.read_csv(ps)
            st = st[(st.features == "AF") & (st.protocol == "chrono")]
            if len(st):
                fig, ax = plt.subplots(figsize=(7, 4))
                for m in MODELS:
                    s = st[st.model == m].groupby("step").f1.mean()
                    if len(s):
                        ax.plot(s.index, s.values, marker="o", ms=3, label=m)
                ax.axvline(43, ls="--", c="grey")
                ax.set_xlabel("Test time step")
                ax.set_ylabel("Illicit-class F1")
                ax.set_title("Per-step F1, chronological split (dashed line: step 43)")
                ax.legend()
                fig.tight_layout()
                fig.savefig(os.path.join(out_dir, "fig_per_step.png"), dpi=200)
                plt.close(fig)
    except Exception as e:
        print("figure step skipped:", e)
    pd.set_option("display.width", 200)
    print("\n=== SUMMARY: F1 mean (AF, unlabeled=ignore) ===")
    print(summ[(summ.features == "AF") & (summ.unlabeled == "ignore")][
        ["protocol", "model", "f1_mean", "f1_std", "pr_auc_mean", "mcc_mean", "n_seeds"]].round(3).to_string(index=False))


# -------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default=None)
    ap.add_argument("--out_dir", default="results")
    ap.add_argument("--synthetic", action="store_true", help="use fake data to smoke-test the code")
    ap.add_argument("--quick", action="store_true", help="2 seeds, small models (smoke test)")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--protocols", nargs="+", default=PROTOCOLS, choices=PROTOCOLS)
    ap.add_argument("--models", nargs="+", default=MODELS, choices=MODELS)
    ap.add_argument("--features", nargs="+", default=FEATURES, choices=FEATURES)
    ap.add_argument("--rf_trees", type=int, default=300)
    ap.add_argument("--xgb_rounds", type=int, default=400)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--dropout", type=float, default=0.5)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--wd", type=float, default=5e-4)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--patience", type=int, default=30)
    ap.add_argument("--summarize_only", action="store_true")
    args = ap.parse_args()
    if args.quick:
        args.seeds, args.rf_trees, args.xgb_rounds, args.epochs, args.patience = 2, 50, 60, 40, 15
    os.makedirs(args.out_dir, exist_ok=True)
    if args.summarize_only:
        summarize(args.out_dir)
        return
    if args.synthetic:
        args.data_dir = os.path.join(args.out_dir, "synthetic_data")
        make_synthetic(args.data_dir)
    if not args.data_dir:
        sys.exit("give --data_dir (folder with the three Elliptic csv files) or --synthetic")
    D = load_elliptic(args.data_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    res_path = os.path.join(args.out_dir, "results_long.csv")
    step_path = os.path.join(args.out_dir, "per_step.csv")
    done = set()
    if os.path.exists(res_path):
        old = pd.read_csv(res_path)
        done = set(zip(old.protocol, old.model, old.features, old.unlabeled, old.seed))
        print(f"resuming: {len(done)} configurations already finished")

    cache = {}
    grid = []
    for protocol, feats, seed in itertools.product(args.protocols, args.features, range(args.seeds)):
        for model in args.models:
            modes = ["ignore", "as_licit"] if model != "GCN" else ["ignore", "drop_graph", "as_licit"]
            for unl in modes:
                grid.append((protocol, model, feats, unl, seed))
    print(f"{len(grid)} configurations in total, {len(grid) - len(done & set(grid))} to run")
    for i, cfg in enumerate(grid, 1):
        if cfg in done:
            continue
        row, steps = run_one(*cfg, D, args, device, cache)
        pd.DataFrame([row]).to_csv(res_path, mode="a", header=not os.path.exists(res_path), index=False)
        if steps:
            pd.DataFrame(steps).to_csv(step_path, mode="a", header=not os.path.exists(step_path), index=False)
        print(f"[{i}/{len(grid)}] {cfg}  F1={row['f1']:.3f}  PR-AUC={row['pr_auc']:.3f}  ({row['seconds']}s)",
              flush=True)
    summarize(args.out_dir)


if __name__ == "__main__":
    main()
