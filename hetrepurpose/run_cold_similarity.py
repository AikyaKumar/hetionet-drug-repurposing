"""S3 (disease-cold): which features carry the transfer from similar diseases, and do location/symptom paths help?

python -m hetrepurpose.run_cold_similarity --data-dir data --seeds 5 --out results

Same disease-cold splits and cold-trained logistic regression as run_cold_disease (so the first row should
reproduce the earlier cold-trained result). New paths, both with the D' == D term removed:
  CtDlAlD  compound treats a disease D' that localizes to the same anatomy as D
  CtDpSpD  compound treats a disease D' that presents the same symptom as D
Tables written: model variants, and a single-feature table (coverage = share of test positives with a non-zero value).
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .baselines import logreg, sample_negatives
from .evaluate import evaluate
from .graph import HetGraph, load_hetionet
from .metapaths import METAPATHS, EXTRA_SIM
from .run_cold_disease import _fit_predict, crossfit_features
from .splits import cpd_matrix, ctd_pairs, pair_matrix, split_diseases

BASE = list(METAPATHS)
TRANSFER = ["CtDrD", "CtDlAlD", "CtDpSpD"]


def _variants(names):
    allp = [n for n in BASE + list(EXTRA_SIM) if n in names]
    base = [n for n in BASE if n in names]
    v = {
        "10 metapaths (reference)": base,
        "10 minus CtDrD": [n for n in base if n != "CtDrD"],
        "10 + location & symptom similarity": allp,
        "12 minus CtDrD": [n for n in allp if n != "CtDrD"],
        "transfer only (CtDrD, CtDlAlD, CtDpSpD)": [n for n in TRANSFER if n in names],
    }
    return {k: x for k, x in v.items() if x}


def run(g: HetGraph, seeds: int, out_dir: Path, neg_ratio: int = 10):
    nC, nD = g.n("Compound"), g.n("Disease")
    c_all, d_all = ctd_pairs(g)
    cpd = cpd_matrix(g, (nC, nD))
    known = pair_matrix((nC, nD), c_all, d_all) | cpd
    rows, feat_rows = [], []
    for seed in range(seeds):
        tr, va, te, (tr_d, va_d, te_d) = split_diseases(d_all, seed)
        pairs = lambda idx: (c_all[idx], d_all[idx])
        F_warm, F_cold, names = crossfit_features(g, d_all, tr, tr_d, len(c_all), seed,
                                                  drop_self_walk=True, extra=True)
        col = {n: i for i, n in enumerate(names)}
        deg = np.bincount(c_all[tr], minlength=nC).astype(float)
        rows.append({"seed": seed, "variant": "popularity (reference)", "n_features": 0,
                     **evaluate(np.repeat(deg[:, None], nD, 1), pairs(te), known)})
        # negatives only from labelled TRAINING diseases
        train_known = pair_matrix((nC, nD), *pairs(tr)) | cpd
        col_ok = np.zeros(nD, dtype=bool)
        col_ok[tr_d] = True
        pos_flat = np.ravel_multi_index(pairs(tr), (nC, nD))
        neg_flat = sample_negatives(train_known | ~col_ok[None, :], neg_ratio * len(pos_flat), seed)
        for label, cols in _variants(names).items():
            ix = [col[n] for n in cols]
            best = None
            for C in (0.01, 0.1, 1.0, 10.0):
                S = _fit_predict(logreg(C), F_cold[..., ix], F_warm[..., ix], pos_flat, neg_flat)
                m = evaluate(S, pairs(va), known)["MRR"]
                if best is None or m > best[0]:
                    best = (m, C, S)
            rows.append({"seed": seed, "variant": label, "n_features": len(ix), **evaluate(best[2], pairs(te), known)})
        # single features on the held-out diseases
        for n in names:
            S = F_warm[:, :, col[n]]
            cov = float((S[pairs(te)] > 0).mean())
            feat_rows.append({"seed": seed, "feature": n, "coverage of test positives": cov,
                              **{k: v for k, v in evaluate(S, pairs(te), known).items() if k in ("AUROC", "MRR", "Hits@10", "Hits@100")}})
        print(f"seed {seed} done ({len(te_d)} test diseases, {len(te)} test positives)", flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    df, fd = pd.DataFrame(rows), pd.DataFrame(feat_rows)
    df.to_csv(out_dir / "cold_similarity_per_seed.csv", index=False)
    fd.to_csv(out_dir / "cold_similarity_features_per_seed.csv", index=False)
    metrics = ["AUROC", "AUPRC", "MRR", "Hits@10", "Hits@50", "Hits@100"]
    agg = df.groupby("variant", sort=False)[metrics].agg(["mean", "std"])
    t1 = pd.DataFrame({m: agg[m]["mean"].map("{:.3f}".format) + " ± " + agg[m]["std"].map("{:.3f}".format) for m in metrics})
    fcols = ["coverage of test positives", "AUROC", "MRR", "Hits@10", "Hits@100"]
    t2 = fd.groupby("feature", sort=False)[fcols].mean().round(3)
    t1.to_csv(out_dir / "cold_similarity_summary.csv")
    t2.to_csv(out_dir / "cold_similarity_features.csv")
    (out_dir / "cold_similarity_summary.md").write_text(t1.to_markdown() + "\n\n" + t2.to_markdown())
    print(t1.to_string()); print(); print(t2.to_string())
    return t1, t2


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    nodes, edges = load_hetionet(a.data_dir)
    run(HetGraph(nodes, edges), a.seeds, Path(a.out))