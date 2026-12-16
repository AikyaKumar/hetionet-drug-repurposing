"""Reliability map for disease-cold prediction: which diseases work, which fail, and is the gain real?

python -m hetrepurpose.run_cold_reliability --data-dir data --repeats 1 --out results

Disease-level 5-fold: every treated disease is held out (all its treats edges hidden) exactly once per repeat.
Models (cold-trained logistic regression, tuned on validation diseases) plus popularity:
  m10       the 10 original metapaths
  m12       10 + CtDlAlD + CtDpSpD (location & symptom similarity)
  transfer  CtDrD, CtDlAlD, CtDpSpD only
Outputs: per-pair ranks, per-disease table, and a summary with
  - macro averages (each disease counts once),
  - paired differences with bootstrap 95% intervals over diseases,
  - results by "support" (how many training diseases are similar to the held-out one),
  - results by compound training degree (does it work for compounds with no known treatment?),
  - best and worst diseases by name.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .baselines import logreg, sample_negatives
from .graph import HetGraph, load_hetionet
from .metapaths import EXTRA_SIM, METAPATHS
from .run_cold_disease import _fit_predict, crossfit_features
from .splits import cpd_matrix, ctd_pairs, kfold_disease_splits, pair_matrix

VARIANTS = {
    "m10": list(METAPATHS),
    "m12": list(METAPATHS) + list(EXTRA_SIM),
    "transfer": ["CtDrD", "CtDlAlD", "CtDpSpD"],
    # with degree features (compound treats degree from kept edges only, compound gene-link degree)
    "m12d": list(METAPATHS) + list(EXTRA_SIM) + ["degCtD", "degCG"],
    "transferd": ["CtDrD", "CtDlAlD", "CtDpSpD", "degCtD"],
    "degonly": ["degCtD", "degCG"],
}


def ranks_for(S, c_idx, d_idx, known):
    out = []
    for c, d in zip(c_idx, d_idx):
        mask = ~known[:, d]
        mask[c] = True
        cand, s = S[mask, d], S[c, d]
        out.append(1 + (cand > s).sum() + 0.5 * ((cand == s).sum() - 1))
    return np.asarray(out, dtype=float)


def _neighbours(g):
    """Boolean disease x disease matrix: similar via DrD, shared anatomy or shared symptom."""
    nD = g.n("Disease")
    parts = {}
    parts["DrD"] = g.matrix("DrD").toarray() > 0
    for rel, key in (("DlA", "anatomy"), ("DpS", "symptom")):
        A = g.matrix(rel)
        parts[key] = (A @ A.T).toarray() > 0
    any_ = parts["DrD"] | parts["anatomy"] | parts["symptom"]
    np.fill_diagonal(any_, False)
    for v in parts.values():
        np.fill_diagonal(v, False)
    return any_, parts["DrD"]


MODS = ["pop", "m10", "m12", "transfer", "m12d", "transferd", "degonly"]


def collect(g: HetGraph, repeats: int = 1, neg_ratio: int = 10, verbose: bool = True) -> pd.DataFrame:
    """Disease-level k-fold on graph g; returns one row per held-out positive with its filtered rank per model."""
    nC, nD = g.n("Compound"), g.n("Disease")
    c_all, d_all = ctd_pairs(g)
    cpd = cpd_matrix(g, (nC, nD))
    known = pair_matrix((nC, nD), c_all, d_all) | cpd
    nb_any, nb_drd = _neighbours(g)
    dag = np.asarray(g.matrix("DaG").sum(1)).ravel()
    n_pos_all = np.bincount(d_all, minlength=nD)
    rows = []
    for rep in range(repeats):
        for fold, tr_d, va_d, te_d in kfold_disease_splits(d_all, rep):
            seed = 100 * rep + fold
            idx = lambda s: np.flatnonzero(np.isin(d_all, s))
            tr, va, te = idx(tr_d), idx(va_d), idx(te_d)
            pairs = lambda i: (c_all[i], d_all[i])
            F_warm, F_cold, names = crossfit_features(g, d_all, tr, tr_d, len(c_all), seed,
                                                      drop_self_walk=True, extra=True, degree=True)
            col = {n: i for i, n in enumerate(names)}
            deg = np.bincount(c_all[tr], minlength=nC).astype(float)
            train_known = pair_matrix((nC, nD), *pairs(tr)) | cpd
            col_ok = np.zeros(nD, dtype=bool)
            col_ok[tr_d] = True
            pos_flat = np.ravel_multi_index(pairs(tr), (nC, nD))
            neg_flat = sample_negatives(train_known | ~col_ok[None, :], neg_ratio * len(pos_flat), seed)
            S_all = {"pop": np.repeat(deg[:, None], nD, 1)}
            for label, cols in VARIANTS.items():
                ix = [col[n] for n in cols if n in col]
                best = None
                for C in (0.01, 0.1, 1.0, 10.0):
                    S = _fit_predict(logreg(C), F_cold[..., ix], F_warm[..., ix], pos_flat, neg_flat)
                    m = float(np.mean(1.0 / ranks_for(S, *pairs(va), known)))
                    if best is None or m > best[0]:
                        best = (m, S)
                S_all[label] = best[1]
            R = {k: ranks_for(S, *pairs(te), known) for k, S in S_all.items()}
            train_mask = np.zeros(nD, dtype=bool)
            train_mask[tr_d] = True
            for j, e in enumerate(te):
                c, d = int(c_all[e]), int(d_all[e])
                rows.append({"repeat": rep, "fold": fold, "disease": d, "name": g.name("Disease", d),
                             "compound": c, "compound_train_degree": int(deg[c]),
                             "n_pos_disease": int(n_pos_all[d]),
                             "support": int((nb_any[d] & train_mask).sum()),
                             "support_drd": int((nb_drd[d] & train_mask).sum()),
                             "gene_degree": int(dag[d]),
                             **{f"rank_{k}": float(R[k][j]) for k in R}})
            if verbose:
                print(f"repeat {rep} fold {fold} done ({len(te_d)} test diseases, {len(te)} positives)", flush=True)
    return pd.DataFrame(rows)


def run(g: HetGraph, repeats: int, out_dir: Path, neg_ratio: int = 10, n_boot: int = 5000):
    P = collect(g, repeats, neg_ratio)
    out_dir.mkdir(parents=True, exist_ok=True)
    P.to_csv(out_dir / "cold_reliability_per_pair.csv", index=False)
    mods = MODS
    for k in mods:
        P[f"rr_{k}"] = 1.0 / P[f"rank_{k}"]
        P[f"h10_{k}"] = (P[f"rank_{k}"] <= 10).astype(float)
        P[f"h100_{k}"] = (P[f"rank_{k}"] <= 100).astype(float)
    agg = {**{f"rr_{k}": "mean" for k in mods}, **{f"h10_{k}": "mean" for k in mods},
           **{f"h100_{k}": "mean" for k in mods},
           "name": "first", "n_pos_disease": "first", "support": "mean", "support_drd": "mean", "gene_degree": "first"}
    D = P.groupby("disease").agg(agg).reset_index()
    D.to_csv(out_dir / "cold_reliability_per_disease.csv", index=False)
    md = []
    # 1 macro
    macro = pd.DataFrame({"MRR": [D[f"rr_{k}"].mean() for k in mods],
                          "Hits@10": [D[f"h10_{k}"].mean() for k in mods],
                          "Hits@100": [D[f"h100_{k}"].mean() for k in mods]}, index=mods).round(3)
    md += [f"## Macro average over {len(D)} held-out diseases (each disease counts once)", macro.to_markdown(), ""]
    # 2 paired
    rng = np.random.RandomState(0)
    prow = []
    for a, b in (("m12", "m10"), ("transfer", "m10"), ("m12", "pop"), ("transfer", "pop"), ("m10", "pop"),
                 ("m12d", "m12"), ("m12d", "pop"), ("transferd", "transfer"), ("degonly", "pop"), ("m12d", "degonly")):
        for met, pre in (("MRR", "rr"), ("Hits@10", "h10")):
            diff = (D[f"{pre}_{a}"] - D[f"{pre}_{b}"]).to_numpy()
            boots = [diff[rng.randint(0, len(diff), len(diff))].mean() for _ in range(n_boot)]
            lo, hi = np.percentile(boots, [2.5, 97.5])
            prow.append({"comparison": f"{a} - {b}", "metric": met, "mean diff": round(diff.mean(), 3),
                         "95% CI": f"[{lo:.3f}, {hi:.3f}]", "diseases better": int((diff > 0).sum()),
                         "worse": int((diff < 0).sum()), "tied": int((diff == 0).sum())})
    md += ["## Paired differences per disease (bootstrap over diseases)", pd.DataFrame(prow).to_markdown(index=False), ""]
    # 3 support buckets
    try:
        D["support bucket"] = pd.qcut(D["support"], 4, duplicates="drop")
    except ValueError:
        D["support bucket"] = "all"
    sb = D.groupby("support bucket", observed=True).agg(
        diseases=("name", "size"), MRR_m12=("rr_m12", "mean"), MRR_pop=("rr_pop", "mean"),
        H10_m12=("h10_m12", "mean"), H100_m12=("h100_m12", "mean"), H100_pop=("h100_pop", "mean")).round(3)
    sp1 = spearmanr(D["support"], D["rr_m12"])[0]
    sp2 = spearmanr(D["n_pos_disease"], D["rr_m12"])[0]
    sp3 = spearmanr(D["gene_degree"], D["rr_m12"])[0]
    md += ["## By support (number of training diseases similar to the held-out disease)", sb.to_markdown(),
           f"\nSpearman with m12 MRR: support {sp1:.2f}, number of known treatments {sp2:.2f}, gene degree {sp3:.2f}", ""]
    # 4 compound degree
    P["compound degree"] = pd.cut(P["compound_train_degree"], [-1, 0, 1, 4, 10**6], labels=["0", "1", "2-4", "5+"])
    cb = P.groupby("compound degree", observed=True).agg(
        positives=("compound", "size"), MRR_m12=("rr_m12", "mean"), MRR_m12d=("rr_m12d", "mean"),
        MRR_pop=("rr_pop", "mean"), H10_m12=("h10_m12", "mean"), H10_m12d=("h10_m12d", "mean"),
        H100_m12=("h100_m12", "mean"), H100_m12d=("h100_m12d", "mean"), H100_pop=("h100_pop", "mean")).round(3)
    cb["share"] = (cb["positives"] / cb["positives"].sum()).round(3)
    md += ["## By compound training degree (number of treats edges the compound has in training)", cb.to_markdown(), ""]
    # 5 best / worst
    cols = ["name", "n_pos_disease", "support", "rr_m12", "h10_m12", "h100_m12", "rr_pop"]
    best, worst = D.sort_values("rr_m12", ascending=False).head(10)[cols], D.sort_values("rr_m12").head(10)[cols]
    md += ["## Ten best diseases (m12 MRR)", best.round(3).to_markdown(index=False), "",
           "## Ten worst diseases (m12 MRR)", worst.round(3).to_markdown(index=False)]
    (out_dir / "cold_reliability_summary.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    nodes, edges = load_hetionet(a.data_dir)
    run(HetGraph(nodes, edges), a.repeats, Path(a.out))