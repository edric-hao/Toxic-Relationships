#!/usr/bin/env python3
"""
Intermediate-layer causal interventions on FINE-TUNED classifiers, with an off-target (cross-task) effect matrix.

For a fine-tuned model k (EsmForSequenceClassification trained on task k, results/<model>/<k>/ incl. weights) and a layer l:
  hook the OUTPUT of encoder block l and project a unit direction d out of EVERY token's hidden state
  (rank-1 ablation inside the network, so all later layers and the classifier head see the edited stream);
  measure the model's own test AUROC on task k.
Directions d_i^l = mass-mean directions of task i (mean-pooled PRETRAINED embeddings, train split; shared coordinates).
Rows: every task i in --direction-tasks (harm tasks + controls); columns: model k.
Reference for each cell: the drop distribution for K random unit directions and K label-permuted directions of task i,
so that 'ablating the harm direction hurts the harm classifier' can be separated from 'ablating ANY direction in this subspace
hurts any classifier'.  Output: drop, null mean/SD, z, empirical p (K+1 floor), per layer.

    python scripts/21_rank_one_ablation.py --model esm2_35m --tasks pft virulence peptide_tox signal_peptide c_secreted \
        --layers 6 9 11 --results-root results --output-dir results/analysis/causal_reduced/esm2_35m
Needs a GPU box with torch/transformers and the fine-tuned weights (keep model.safetensors for the seed-42 runs).
"""
import argparse
import json
import os
import pickle

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, EsmForSequenceClassification

from plm_common import HF_IDS, MAX_LEN
from stats_common import auroc, csv_dir, empirical_p, mm, unit


def load_dir_inputs(emb_root, model, task, layer, pooling="mean"):
    out = {}
    for sp in ("train",):
        with open(os.path.join(emb_root, "pretrained", model, task, f"{sp}_embeddings.pkl"), "rb") as f:
            e = pickle.load(f)
    X = np.asarray(e[pooling][:, layer, :], dtype=np.float64)
    return X, np.asarray(e["labels"]).astype(int)


def perm_dir(X, y, rng):
    return unit(mm(X, rng.permutation(y)))


class Ablate:
    """Context manager: project `d` out of every token's hidden state at the output of encoder block `layer` (1-indexed)."""

    def __init__(self, backbone, layer, d, device):
        self.block = backbone.encoder.layer[layer - 1]
        self.d = None if d is None else torch.tensor(d, dtype=torch.float32, device=device)
        self.h = None

    def __enter__(self):
        if self.d is not None:
            def hook(module, args, out):
                hs = out[0] if isinstance(out, tuple) else out
                hs = hs - (hs @ self.d)[..., None] * self.d
                return (hs,) + tuple(out[1:]) if isinstance(out, tuple) else hs
            self.h = self.block.register_forward_hook(hook)
        return self

    def __exit__(self, *a):
        if self.h is not None:
            self.h.remove()


@torch.no_grad()
def scores(model, tok, seqs, device, bs):
    out = []
    for i in range(0, len(seqs), bs):
        enc = tok(seqs[i:i + bs], return_tensors="pt", truncation=True, max_length=MAX_LEN + 2, padding=True)
        enc = {k: v.to(device) for k, v in enc.items()}
        lg = model(**enc).logits.float()
        out.append((lg[:, 1] - lg[:, 0]).cpu().numpy())
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tasks", nargs="+", required=True, help="tasks with a fine-tuned model AND pretrained embeddings")
    ap.add_argument("--direction-tasks", nargs="+", default=None, help="default: same as --tasks")
    ap.add_argument("--layers", nargs="+", type=int, required=True)
    ap.add_argument("--results-root", default="results")
    ap.add_argument("--emb-root", default="results/embeddings")
    ap.add_argument("--harm-dir", default="data/splits")
    ap.add_argument("--ctrl-dir", default="data/splits_ctrl")
    ap.add_argument("--k-null", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-test", type=int, default=600, help="cap on test rows per task (stratified-free subsample)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--output-dir", required=True)
    a = ap.parse_args()
    os.makedirs(a.output_dir, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    dtasks = a.direction_tasks or a.tasks
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = {"model": a.model, "layers": a.layers, "k_null": a.k_null, "cells": {}}

    for k in a.tasks:
        mdir = os.path.join(a.results_root, a.model, k)
        tok = AutoTokenizer.from_pretrained(mdir)
        model = EsmForSequenceClassification.from_pretrained(mdir, torch_dtype=torch.float32).to(device).eval()
        te = pd.read_csv(os.path.join(csv_dir(k, a.harm_dir, a.ctrl_dir), k, "test.csv"))
        if len(te) > a.max_test:
            te = te.sample(n=a.max_test, random_state=a.seed).reset_index(drop=True)
        seqs, y = te["sequence"].tolist(), te["label"].astype(int).to_numpy()
        base = auroc(y, scores(model, tok, seqs, device, a.batch_size))
        print(f"[{k}] baseline test AUROC {base:.4f}")
        for layer in a.layers:
            for i in dtasks:
                X, yi = load_dir_inputs(a.emb_root, a.model, i, layer)
                d = unit(mm(X, yi))
                with Ablate(model.esm, layer, d, device):
                    au = auroc(y, scores(model, tok, seqs, device, a.batch_size))
                drop = base - au
                null = {"random": [], "label_permuted": []}
                for _ in range(a.k_null):
                    r = unit(rng.standard_normal(len(d)))
                    with Ablate(model.esm, layer, r, device):
                        null["random"].append(base - auroc(y, scores(model, tok, seqs, device, a.batch_size)))
                    with Ablate(model.esm, layer, perm_dir(X, yi, rng), device):
                        null["label_permuted"].append(base - auroc(y, scores(model, tok, seqs, device, a.batch_size)))
                cell = {"baseline": base, "ablated": au, "drop": drop, "cos_to_own_direction": None}
                for nm, v in null.items():
                    cell[nm] = {"mean": float(np.mean(v)), "sd": float(np.std(v)), "z": float((drop - np.mean(v)) / (np.std(v) + 1e-9)),
                                "p": empirical_p(drop, v)}
                out["cells"][f"L{layer}|dir={i}|model={k}"] = cell
                print(f"  L{layer:2d} dir {i:15s}: AUROC {au:.3f} drop {drop:+.3f} | random {cell['random']['mean']:+.3f}±{cell['random']['sd']:.3f}"
                      f" (z {cell['random']['z']:+.1f}) | label-perm {cell['label_permuted']['mean']:+.3f} (z {cell['label_permuted']['z']:+.1f})")
        del model
        torch.cuda.empty_cache()

    json.dump(out, open(os.path.join(a.output_dir, "causal.json"), "w"), indent=1)
    print("->", os.path.join(a.output_dir, "causal.json"))


if __name__ == "__main__":
    main()
