"""
Tests for the analysis scripts (stats_common, 17, 18, 19, 20 helpers) on SYNTHETIC embeddings with a known ground truth:
 * 3 'harm' tasks share a common latent direction, 6 controls use independent directions  -> specificity must be detected
 * same data but harm directions independent -> specificity must NOT be detected
    python -m unittest discover -s tests -p "test_analysis.py"
"""
import json
import os
import pickle
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import stats_common as R  # noqa: E402

AA = "ACDEFGHIKLMNPQRSTVWY"
D, L, MODEL = 24, 3, "toy"


def make_world(root, shared_harm, seed=0, n=(160, 60, 80)):
    """Write csv splits + pretrained embedding pickles for all tasks into root. Returns nothing."""
    rng = np.random.default_rng(seed)
    shared = rng.standard_normal(D)
    for t in R.ALL_TASKS:
        own = rng.standard_normal(D)
        sig = (0.6 * shared + 0.8 * own) if (shared_harm and t in R.HARM) else own
        sig = 1.5 * sig / np.linalg.norm(sig)
        base = os.path.join(root, "data", "splits_ctrl" if t in R.CTRL_DIR_TASKS else "splits", t)
        os.makedirs(base, exist_ok=True)
        edir = os.path.join(root, "results", "embeddings", "pretrained", MODEL, t)
        os.makedirs(edir, exist_ok=True)
        fam = [("".join(rng.choice(list(AA), size=40))) for _ in range(30)]  # homology families
        for sp, ns in zip(("train", "val", "test"), n):
            y = rng.integers(0, 2, size=ns)
            seqs = []
            for _ in range(ns):
                f = fam[rng.integers(len(fam))]
                m = list(f)
                for k in rng.integers(0, 40, size=4):
                    m[k] = AA[rng.integers(20)]
                seqs.append("".join(m) + "".join(rng.choice(list(AA), size=int(rng.integers(5, 30)))))
            ids = [f"{t}_{sp}_{i}" for i in range(ns)]
            pd.DataFrame({"id": ids, "sequence": seqs, "label": y}).to_csv(os.path.join(base, f"{sp}.csv"), index=False)
            X = rng.standard_normal((ns, L + 1, D)).astype(np.float32)
            for l in range(1, L + 1):
                X[:, l, :] += (2 * y[:, None] - 1) * sig[None, :] * (0.6 + 0.2 * l)
            pickle.dump({"cls": X, "mean": X.copy(), "labels": y, "ids": ids}, open(os.path.join(edir, f"{sp}_embeddings.pkl"), "wb"))


def run(script, args, cwd):
    env = dict(os.environ, PYTHONPATH=os.path.join(ROOT, "scripts"))
    r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", script)] + args, cwd=cwd, env=env,
                       capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(f"{script} failed:\n{r.stdout[-1500:]}\n{r.stderr[-3000:]}")
    return r.stdout


class TestHelpers(unittest.TestCase):
    def test_holm_bh(self):
        p = [0.01, 0.04, 0.03, 0.005]
        h, b = R.holm(p), R.benjamini_hochberg(p)
        self.assertTrue(np.all(h >= np.asarray(p)) and np.all(b <= h + 1e-12))
        self.assertAlmostEqual(h[3], 0.02)  # smallest p * m

    def test_permutation_exact(self):
        names = [f"t{i}" for i in range(6)]
        A = np.full((6, 6), 0.1)
        for i in range(3):
            for j in range(3):
                A[i, j] = 0.8
        res = R.permutation_specificity(A, names, names[:3])
        self.assertEqual(res["n_subsets"], 20)
        self.assertAlmostEqual(res["p_one_sided"], 1 / 20)

    def test_p_floor(self):
        self.assertAlmostEqual(R.empirical_p(1.0, np.zeros(9999)), 1 / 10000)

    def test_cluster_resample_whole_clusters(self):
        g = np.array([0, 0, 1, 1, 1, 2])
        idx = R.cluster_resample(g, np.random.default_rng(0))
        self.assertTrue(set(g[idx]) <= {0, 1, 2})

    def test_whitener_identity(self):
        X = np.random.default_rng(0).standard_normal((2000, 5)) * np.array([5, 1, 1, 1, .2])
        mu, W = R.whitener(X, ridge=1e-6)
        C = np.cov((X - mu) @ W, rowvar=False)
        self.assertTrue(np.allclose(C, np.eye(5), atol=0.05))

    def test_kmer_groups_short(self):
        g = R.kmer_groups(["AAAAAAAAAA", "AAAAAAAAAA", "CDEFGHIKLM", "AC"])
        self.assertEqual(g[0], g[1])
        self.assertNotEqual(g[0], g[2])


class TestPipelines(unittest.TestCase):
    def _geo(self, shared):
        with tempfile.TemporaryDirectory() as tmp:
            make_world(tmp, shared)
            out = os.path.join(tmp, "out")
            run("17_direction_geometry.py", ["--model", MODEL, "--pooling", "mean", "--output-dir", out, "--n-boot", "10"], tmp)
            return json.load(open(os.path.join(out, "geometry_mean.json")))

    def test_geometry_detects_shared_subspace(self):
        g = self._geo(True)
        r = g["layers"][str(L)]["raw"]
        self.assertGreater(r["harm_harm_abs"], 2 * r["control_control_abs"])
        self.assertLessEqual(r["permutation"]["p_one_sided"], 0.05)
        self.assertEqual(r["permutation"]["n_subsets"], 84)  # C(9,3)
        self.assertIn("bootstrap_ci95", g["layers"][str(L)]["whitened"])

    def test_geometry_null_world(self):
        g = self._geo(False)
        r = g["layers"][str(L)]["raw"]
        self.assertGreater(r["permutation"]["p_one_sided"], 0.05)
        self.assertLess(abs(r["harm_harm_abs"] - r["control_control_abs"]), 0.25)

    def test_stats_pipeline(self):
        with tempfile.TemporaryDirectory() as tmp:
            make_world(tmp, True)
            out = os.path.join(tmp, "out")
            run("18_probe_stats.py", ["--model", MODEL, "--pooling", "mean", "--output-dir", out, "--n-boot", "30",
                                         "--n-null", "1500"], tmp)
            s = json.load(open(os.path.join(out, "stats_mean.json")))
            self.assertEqual(len(s["probes"]), 9)
            self.assertGreater(s["probes"]["pft"]["mm"]["auroc"], 0.7)
            self.assertEqual(s["transfer"]["n_pairs"], 72)
            self.assertLess(s["cosine_nulls"]["min_attainable_p"], 1e-3)
            pair = s["transfer"]["pairs"]["pft->virulence"]
            self.assertGreaterEqual(pair["p_holm"], pair["p_two_sided_vs_perm_null"])
            cat = s["transfer"]["mean_signed_auroc_by_category"]
            self.assertGreater(cat["harm->harm"], cat["control->control"])
            layer = next(iter(s["cosine_nulls"]["layers"].values()))
            self.assertTrue(all(0 < v["p_label_permuted"] <= 1 for v in layer.values()))

    def test_baselines_stratified(self):
        with tempfile.TemporaryDirectory() as tmp:
            make_world(tmp, True)
            out = os.path.join(tmp, "b.json")
            run("19_baselines.py", ["--tasks", "pft", "c_enzyme", "--model", MODEL, "--pooling", "mean",
                                             "--min-class", "3", "--output", out], tmp)
            b = json.load(open(out))
            self.assertIn("all", b["pft"]["bins"])
            self.assertIn("plm_mm", b["pft"]["bins"]["all"])


if __name__ == "__main__":
    unittest.main()
