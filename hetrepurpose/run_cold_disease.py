"""S3: disease-cold evaluation. Whole diseases are hidden (all their treats edges), as for a disease with no known treatment.

python -m hetrepurpose.run_cold_disease --data-dir data --seeds 5 --out results

Models (all evaluated on the SAME held-out diseases, features computed without their treats edges):
  random, popularity, best single metapath (chosen on validation diseases)
  logistic regression, warm-trained : trained on features where each training disease still sees its own treats edges
  logistic regression, cold-trained : trained on cross-fitted features, where each training disease's own treats edges
                                      are hidden (4 folds), so training looks like the cold test situation
Uses the no-self-walk CcSEcCtD (drop_self_walk=True).
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .baselines import logreg, sample_negatives
from .evaluate import evaluate
from .graph import HetGraph, load_hetionet
from .metapaths import metapath_features
from .splits import cpd_matrix, ctd_pairs, pair_matrix, split_diseases


def crossfit_features(g, d_all, keep_tr_idx, tr_dis, n_edges, seed, k=4, **kw):
    """F_warm: features with all training treats edges visible. F_cold: for each training disease,
    features computed with that disease's own treats edges hidden (cross-fitting over k disease folds)."""
    keep = np.zeros(n_edges, dtype=bool)
    keep[keep_tr_idx] = True
    F_warm, names = metapath_features(g, keep, **kw)
    F_cold = F_warm.copy()
    folds = np.array_split(np.random.RandomState(seed).permutation(tr_dis), k)
    for fd in folds:
        kf = np.zeros(n_edges, dtype=bool)
        kf[keep_tr_idx[~np.isin(d_all[keep_tr_idx], fd)]] = True
        Ff, _ = metapath_features(g, kf, **kw)
        F_cold[:, fd, :] = Ff[:, fd, :]
    return F_warm, F_cold, names


def _fit_predict(make_clf, F_train, F_eval, pos_flat, neg_flat):
    K = F_train.shape[-1]
    idx = np.r_[pos_flat, neg_flat]
    y = np.r_[np.ones(len(pos_flat)), np.zeros(len(neg_flat))]
    clf = make_clf().fit(F_train.reshape(-1, K)[idx], y)
    return clf.predict_proba(F_eval.reshape(-1, K))[:, 1].reshape(F_eval.shape[:2])


def run(g: HetGraph, seeds: int, out_dir: Path, neg_ratio: int = 10):
    nC, nD = g.n("Compound"), g.n("Disease")
    c_all, d_all = ctd_pairs(g)
    cpd = cpd_matrix(g, (nC, nD))
    known = pair_matrix((nC, nD), c_all, d_all) | cpd
    rows = []
    for seed in range(seeds):
        tr, va, te, (tr_d, va_d, te_d) = split_diseases(d_all, seed)
        pairs = lambda idx: (c_all[idx], d_all[idx])
        F_warm, F_cold, names = crossfit_features(g, d_all, tr, tr_d, len(c_all), seed, drop_self_walk=True)
        info = {"seed": seed, "n_test_diseases": len(te_d), "n_test_pos": len(te)}
        res = {}
        res["random"] = evaluate(np.random.RandomState(seed).rand(nC, nD), pairs(te), known)
        deg = np.bincount(c_all[tr], minlength=nC).astype(float)
        res["popularity (compound degree)"] = evaluate(np.repeat(deg[:, None], nD, 1), pairs(te), known)
        val_mrr = [evaluate(F_warm[:, :, k], pairs(va), known)["MRR"] for k in range(len(names))]
        k = int(np.argmax(val_mrr))
        res[f"best single metapath ({names[k]})"] = evaluate(F_warm[:, :, k], pairs(te), known)
        # negatives only from TRAINING diseases that have labels (untreated/held-out diseases are not used)
        train_known = pair_matrix((nC, nD), *pairs(tr)) | cpd
        col_ok = np.zeros(nD, dtype=bool)
        col_ok[tr_d] = True
        blocked = train_known | ~col_ok[None, :]
        pos_flat = np.ravel_multi_index(pairs(tr), (nC, nD))
        neg_flat = sample_negatives(blocked, neg_ratio * len(pos_flat), seed)
        for label, F_train in (("warm-trained", F_warm), ("cold-trained", F_cold)):
            best = None
            for C in (0.01, 0.1, 1.0, 10.0):
                S = _fit_predict(logreg(C), F_train, F_warm, pos_flat, neg_flat)
                m = evaluate(S, pairs(va), known)["MRR"]
                if best is None or m > best[0]:
                    best = (m, C, S)
            res[f"logistic regression, {label}"] = evaluate(best[2], pairs(te), known)
        for method, m in res.items():
            rows.append({**info, "method": method, **m})
        print(f"seed {seed} done ({len(te_d)} test diseases, {len(te)} test positives)", flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "cold_disease_per_seed.csv", index=False)
    metrics = ["AUROC", "AUPRC", "MRR", "Hits@10", "Hits@50", "Hits@100"]
    d2 = df.assign(method=df.method.str.replace(r" \(.*\)", "", regex=True))
    agg = d2.groupby("method")[metrics].agg(["mean", "std"])
    table = pd.DataFrame({m: agg[m]["mean"].map("{:.3f}".format) + " ± " + agg[m]["std"].map("{:.3f}".format) for m in metrics})
    table.to_csv(out_dir / "cold_disease_summary.csv")
    note = f"\n\nTest diseases per seed: {df.n_test_diseases.mean():.1f}; test positives per seed: {df.n_test_pos.mean():.1f} (range {df.n_test_pos.min()}-{df.n_test_pos.max()})"
    (out_dir / "cold_disease_summary.md").write_text(table.to_markdown() + note)
    print(table.to_string()); print(note)
    return table


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    nodes, edges = load_hetionet(a.data_dir)
    run(HetGraph(nodes, edges), a.seeds, Path(a.out))