"""
Shared helpers for the analysis scripts 17, 18 and 19.  Self-contained: needs only the embedding pickles
(results/embeddings/pretrained/<model>/<task>/{train,val,test}_embeddings.pkl, produced by 02) and the split CSVs.

Task registry: harm tasks D1-D3 and the control D4 live in data/splits, the new matched controls
(16_build_controls.py) in data/splits_ctrl.
"""
import importlib.util
import itertools
import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HARM = ["pft", "virulence", "peptide_tox"]
CONTROLS = ["signal_peptide", "c_sp_masked", "c_secreted", "c_channel", "c_enzyme", "c_hormone"]
ALL_TASKS = HARM + CONTROLS
CTRL_DIR_TASKS = {"c_sp_masked", "c_secreted", "c_channel", "c_enzyme", "c_hormone", "peptide_tox_hom"}
_HERE = os.path.dirname(os.path.abspath(__file__))


def _load_builder():
    spec = importlib.util.spec_from_file_location("build_controls", os.path.join(_HERE, "16_build_controls.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def kmer_groups(seqs, k=5, frac=0.30):
    """Homology groups (k-mer union-find). Peptides shorter than k+2 residues become singletons."""
    seqs = [s if len(s) >= k + 2 else s + "".join(chr(65 + (i + j) % 26) for j in range(k + 2)) for i, s in enumerate(seqs)]
    return _load_builder().kmer_groups(seqs, k=k, frac=frac)


def csv_dir(task, harm_dir="data/splits", ctrl_dir="data/splits_ctrl"):
    return ctrl_dir if task in CTRL_DIR_TASKS else harm_dir


def auroc(y, s):
    y = np.asarray(y)
    return float(roc_auc_score(y, s)) if len(np.unique(y)) == 2 else float("nan")


def unit(v):
    v = np.asarray(v, dtype=np.float64)
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else np.zeros_like(v)


def mm(X, y):
    return X[y == 1].mean(0) - X[y == 0].mean(0)


class Task:
    """Pretrained embeddings of one task for one model and pooling: X[split] (N, L+1, D), y[split], seq[split]."""

    def __init__(self, name, X, y, seq):
        self.name, self.X, self.y, self.seq = name, X, y, seq
        self._groups = {}

    @property
    def n_layers(self):
        return self.X["train"].shape[1]

    def groups(self, split, cache_dir=None):
        key = split
        if key in self._groups:
            return self._groups[key]
        path = os.path.join(cache_dir, f"groups_{self.name}_{split}.json") if cache_dir else None
        if path and os.path.exists(path):
            g = json.load(open(path))
        else:
            g = [int(x) for x in kmer_groups(list(self.seq[split]))]
            if path:
                os.makedirs(cache_dir, exist_ok=True)
                json.dump(g, open(path, "w"))
        self._groups[key] = np.asarray(g)
        return self._groups[key]


def load_task(emb_root, model, task, pooling="cls", harm_dir="data/splits", ctrl_dir="data/splits_ctrl", space="pretrained"):
    import pickle
    X, y, seq = {}, {}, {}
    for sp in ("train", "val", "test"):
        with open(os.path.join(emb_root, space, model, task, f"{sp}_embeddings.pkl"), "rb") as f:
            e = pickle.load(f)
        df = pd.read_csv(os.path.join(csv_dir(task, harm_dir, ctrl_dir), task, f"{sp}.csv"))
        if [str(i) for i in e["ids"]] != [str(i) for i in df["id"]]:
            raise ValueError(f"{task}/{sp}: embedding ids differ from csv")
        X[sp] = np.asarray(e[pooling], dtype=np.float32)
        y[sp] = df["label"].astype(int).to_numpy()
        seq[sp] = df["sequence"].tolist()
    return Task(task, X, y, seq)


def select_layer(task):
    """Layer with the highest VAL AUROC of the mass-mean probe (never test). Layer-0 <cls> is degenerate -> skipped."""
    best, best_a = 1, -1.0
    for l in range(1, task.n_layers):
        d = mm(task.X["train"][:, l, :].astype(np.float64), task.y["train"])
        a = auroc(task.y["val"], task.X["val"][:, l, :] @ d)
        if a > best_a:
            best, best_a = l, a
    return best, best_a


# ------------------------------------------------------------------------------------------ geometry helpers
def whitener(Xpool, ridge=1e-2):
    """Return (mean, W) with W = (Sigma + ridge*tr(Sigma)/D * I)^(-1/2) fit on pooled rows (centering + whitening)."""
    Xp = np.asarray(Xpool, dtype=np.float64)
    mu = Xp.mean(0)
    C = np.cov(Xp - mu, rowvar=False)
    lam = ridge * np.trace(C) / C.shape[0]
    w, V = np.linalg.eigh(C + lam * np.eye(C.shape[0]))
    return mu, (V / np.sqrt(np.maximum(w, 1e-12))) @ V.T


AA = "ACDEFGHIKLMNPQRSTVWY"


def nuisance_features(seqs):
    """Length (log) + 20 amino-acid fractions: the covariates regressed out in the 'residualized' geometry."""
    out = np.zeros((len(seqs), 21))
    for i, s in enumerate(seqs):
        L = max(len(s), 1)
        out[i, 0] = np.log(L)
        for j, a in enumerate(AA):
            out[i, 1 + j] = s.count(a) / L
    return out


def residualizer(Z, X, ridge=1e-3):
    """Fit linear map Z->X on pooled rows; return fn(Z,X)->X - pred (nuisance regressed out)."""
    Z = np.asarray(Z, dtype=np.float64)
    zm, zs = Z.mean(0), Z.std(0) + 1e-9
    Zs = (Z - zm) / zs
    Zs = np.c_[np.ones(len(Zs)), Zs]
    Xm = np.asarray(X, dtype=np.float64)
    B = np.linalg.solve(Zs.T @ Zs + ridge * np.eye(Zs.shape[1]), Zs.T @ Xm)

    def f(Zn, Xn):
        Zn = np.c_[np.ones(len(Zn)), (np.asarray(Zn, dtype=np.float64) - zm) / zs]
        return np.asarray(Xn, dtype=np.float64) - Zn @ B
    return f


def cosine_matrix(dirs):
    D = np.stack([unit(d) for d in dirs])
    return D @ D.T


# ------------------------------------------------------------------------------------------ statistics
def holm(pvals):
    """Holm-Bonferroni adjusted p-values (same order as input)."""
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * p[i])
        adj[i] = min(1.0, run)
    return adj


def benjamini_hochberg(pvals):
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    order = np.argsort(p)[::-1]
    adj, prev = np.empty(m), 1.0
    for rank, i in enumerate(order):
        prev = min(prev, p[i] * m / (m - rank))
        adj[i] = prev
    return adj


def empirical_p(obs, null, two_sided=False):
    null = np.asarray(null)
    if two_sided:
        return float((1 + np.sum(np.abs(null) >= abs(obs))) / (1 + len(null)))
    return float((1 + np.sum(null >= obs)) / (1 + len(null)))


def cluster_resample(groups, rng):
    """Indices of a cluster bootstrap: draw whole clusters with replacement until n rows are reached (approx. n)."""
    groups = np.asarray(groups)
    uniq, inv = np.unique(groups, return_inverse=True)
    members = [np.where(inv == k)[0] for k in range(len(uniq))]
    pick = rng.integers(0, len(uniq), size=len(uniq))
    return np.concatenate([members[k] for k in pick])


def permutation_specificity(cos_abs, tasks, harm):
    """EXACT permutation test over all |harm|-subsets of the tasks.
    stat(S) = mean |cos| within S  -  mean |cos| between S and the rest.
    Returns observed stat, null distribution (all subsets), one-sided p (>= observed), rank, n_subsets."""
    idx = {t: i for i, t in enumerate(tasks)}
    k = len(harm)

    def stat(S):
        rest = [i for i in range(len(tasks)) if i not in S]
        within = [cos_abs[a, b] for a, b in itertools.combinations(S, 2)]
        between = [cos_abs[a, b] for a in S for b in rest]
        return float(np.mean(within) - np.mean(between))

    obs = stat([idx[h] for h in harm])
    null = [stat(list(S)) for S in itertools.combinations(range(len(tasks)), k)]
    p = float(np.mean(np.asarray(null) >= obs - 1e-12))
    return {"observed": obs, "p_one_sided": p, "n_subsets": len(null), "null_mean": float(np.mean(null)),
            "null_sd": float(np.std(null)), "null_max": float(np.max(null))}
