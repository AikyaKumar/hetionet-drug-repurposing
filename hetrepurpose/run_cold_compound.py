"""S2: compound-cold evaluation. Whole compounds (all their treats edges) are hidden, grouped by chemical-similarity
clusters, as for a drug with no known indication.

python -m hetrepurpose.run_cold_compound --data-dir data --repeats 1 --out results

Compound-level 5-fold: every treated compound is held out exactly once. Compounds that resemble each other (CrC edge
between two treated compounds) are always held out together, so no near-duplicate of a test compound is in training.
For a held-out compound its own treats edges are hidden, so CtDrD, CtDlAlD and CtDpSpD are exactly zero. Because every
treated near-duplicate is held out with it, CrCtD is also exactly zero by design. What remains is gene-based evidence
plus transfer through shared side effects with other treated compounds (CcSEcCtD). Training features are cross-fitted by cluster
so training looks like the cold test. Ranking is per held-out positive: the rank of the compound among all compounds
for its disease (filtered, other known positives removed).
Models:  random | degCG (compound gene-link count) | genes7 (gene/pathway paths only) | avail9 (10 minus CtDrD)
         | m12 (all 12; the own-treats columns are zero for cold compounds)
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .baselines import logreg, sample_negatives
from .graph import HetGraph, load_hetionet
from .metapaths import EXTRA_SIM, METAPATHS, metapath_features
from .run_cold_disease import _fit_predict
from .run_cold_reliability import ranks_for
from .splits import compound_clusters, cpd_matrix, ctd_pairs, kfold_compound_splits, pair_matrix

GENES7 = ["CbGaD", "CuGdD", "CdGuD", "CuGuD", "CdGdD", "CbGiGaD", "CbGpPWpGaD"]
AVAIL9 = [n for n in METAPATHS if n != "CtDrD"]
M12 = list(METAPATHS) + list(EXTRA_SIM)
MODS = ["rand", "degcg", "genes7", "avail9", "m12"]


def crossfit_features_by_compound(g, c_all, cluster_of, tr_idx, tr_c, n_edges, seed, k=4, **kw):
    """F_warm: all training treats edges visible. F_cold: for each training compound, features computed with that
    compound's own treats edges hidden; the hidden groups are whole similarity clusters (cross-fitting over k folds)."""
    keep = np.zeros(n_edges, dtype=bool)
    keep[tr_idx] = True
    F_warm, names = metapath_features(g, keep, **kw)
    F_cold = F_warm.copy()
    cl = np.random.RandomState(seed).permutation(np.unique(cluster_of[tr_c]))
    for part in np.array_split(cl, k):
        fc = tr_c[np.isin(cluster_of[tr_c], part)]
        kf = np.zeros(n_edges, dtype=bool)
        kf[tr_idx[~np.isin(c_all[tr_idx], fc)]] = True
        Ff, _ = metapath_features(g, kf, **kw)
        F_cold[fc, :, :] = Ff[fc, :, :]
    return F_warm, F_cold, names


def collect(g: HetGraph, repeats: int = 1, neg_ratio: int = 10, verbose: bool = True) -> pd.DataFrame:
    nC, nD = g.n("Compound"), g.n("Disease")
    c_all, d_all = ctd_pairs(g)
    cpd = cpd_matrix(g, (nC, nD))
    known = pair_matrix((nC, nD), c_all, d_all) | cpd
    treated, cluster_of = compound_clusters(g, c_all)
    deg_cg = np.zeros(nC)
    for me in ("CbG", "CuG", "CdG"):
        if me in g.rel:
            deg_cg += np.bincount(g.rel[me].src, minlength=nC)
    rows = []
    for rep in range(repeats):
        for fold, tr_c, va_c, te_c in kfold_compound_splits(c_all, cluster_of, rep):
            seed = 100 * rep + fold
            idx = lambda s: np.flatnonzero(np.isin(c_all, s))
            tr, va, te = idx(tr_c), idx(va_c), idx(te_c)
            pairs = lambda i: (c_all[i], d_all[i])
            F_warm, F_cold, names = crossfit_features_by_compound(
                g, c_all, cluster_of, tr, tr_c, len(c_all), seed, drop_self_walk=True, extra=True)
            col = {n: i for i, n in enumerate(names)}
            train_known = pair_matrix((nC, nD), *pairs(tr)) | cpd
            row_ok = np.zeros(nC, dtype=bool)
            row_ok[tr_c] = True
            pos_flat = np.ravel_multi_index(pairs(tr), (nC, nD))
            neg_flat = sample_negatives(train_known | ~row_ok[:, None], neg_ratio * len(pos_flat), seed)
            S_all = {"rand": np.random.RandomState(seed).rand(nC, nD),
                     "degcg": np.repeat(deg_cg[:, None], nD, 1)}
            for label, cols in (("genes7", GENES7), ("avail9", AVAIL9), ("m12", M12)):
                ix = [col[n] for n in cols if n in col]
                best = None
                for C in (0.01, 0.1, 1.0, 10.0):
                    S = _fit_predict(logreg(C), F_cold[..., ix], F_warm[..., ix], pos_flat, neg_flat)
                    m = float(np.mean(1.0 / ranks_for(S, *pairs(va), known)))
                    if best is None or m > best[0]:
                        best = (m, S)
                S_all[label] = best[1]
            R = {k: ranks_for(S, *pairs(te), known) for k, S in S_all.items()}
            dis_deg = np.bincount(d_all[tr], minlength=nD)
            csize = np.bincount(cluster_of[treated])
            for j, e in enumerate(te):
                c, d = int(c_all[e]), int(d_all[e])
                rows.append({"repeat": rep, "fold": fold, "compound": c, "name": g.name("Compound", c),
                             "disease": d, "disease_name": g.name("Disease", d),
                             "disease_train_degree": int(dis_deg[d]), "compound_gene_links": int(deg_cg[c]),
                             "cluster_size": int(csize[cluster_of[c]]),
                             **{f"rank_{k}": float(R[k][j]) for k in R}})
            if verbose:
                print(f"repeat {rep} fold {fold} done ({len(te_c)} test compounds, {len(te)} positives)", flush=True)
    return pd.DataFrame(rows)


def run(g: HetGraph, repeats: int, out_dir: Path, n_boot: int = 5000):
    P = collect(g, repeats)
    out_dir.mkdir(parents=True, exist_ok=True)
    P.to_csv(out_dir / "cold_compound_per_pair.csv", index=False)
    for k in MODS:
        P[f"rr_{k}"] = 1.0 / P[f"rank_{k}"]
        P[f"h10_{k}"] = (P[f"rank_{k}"] <= 10).astype(float)
        P[f"h100_{k}"] = (P[f"rank_{k}"] <= 100).astype(float)
    agg = {f"{p}_{k}": "mean" for k in MODS for p in ("rr", "h10", "h100")}
    Cm = P.groupby("compound").agg(agg).reset_index()                    # each held-out compound counts once
    md = ["Features that are zero for every held-out compound by design: CtDrD, CtDlAlD, CtDpSpD, CrCtD.", "",
          f"## Macro average over {len(Cm)} held-out compounds (each compound counts once)",
          pd.DataFrame({"MRR": [Cm[f"rr_{k}"].mean() for k in MODS], "Hits@10": [Cm[f"h10_{k}"].mean() for k in MODS],
                        "Hits@100": [Cm[f"h100_{k}"].mean() for k in MODS]}, index=MODS).round(3).to_markdown(), ""]
    rng = np.random.RandomState(0)
    prow = []
    for a, b in (("degcg", "rand"), ("genes7", "degcg"), ("avail9", "degcg"), ("avail9", "genes7"), ("m12", "avail9")):
        for met, pre in (("MRR", "rr"), ("Hits@10", "h10"), ("Hits@100", "h100")):
            diff = (Cm[f"{pre}_{a}"] - Cm[f"{pre}_{b}"]).to_numpy()
            boots = [diff[rng.randint(0, len(diff), len(diff))].mean() for _ in range(n_boot)]
            lo, hi = np.percentile(boots, [2.5, 97.5])
            prow.append({"comparison": f"{a} - {b}", "metric": met, "mean diff": round(diff.mean(), 3),
                         "95% CI": f"[{lo:.3f}, {hi:.3f}]", "compounds better": int((diff > 0).sum()),
                         "worse": int((diff < 0).sum()), "tied": int((diff == 0).sum())})
    md += ["## Paired differences per compound (bootstrap over compounds)", pd.DataFrame(prow).to_markdown(index=False), ""]
    P["disease training degree"] = pd.cut(P["disease_train_degree"], [-1, 0, 4, 14, 10**6], labels=["0", "1-4", "5-14", "15+"])
    db = P.groupby("disease training degree", observed=True).agg(
        positives=("compound", "size"), MRR_avail9=("rr_avail9", "mean"), H10_avail9=("h10_avail9", "mean"),
        H100_avail9=("h100_avail9", "mean"), H100_genes7=("h100_genes7", "mean"), H100_degcg=("h100_degcg", "mean")).round(3)
    md += ["## By how many treatments the disease has in training (transfer from other compounds needs these)", db.to_markdown(), ""]
    P["compound gene links"] = pd.cut(P["compound_gene_links"], [-1, 0, 5, 20, 10**6], labels=["0", "1-5", "6-20", "21+"])
    gb = P.groupby("compound gene links", observed=True).agg(
        positives=("compound", "size"), MRR_avail9=("rr_avail9", "mean"), H100_avail9=("h100_avail9", "mean"),
        H100_genes7=("h100_genes7", "mean"), H100_degcg=("h100_degcg", "mean")).round(3)
    md += ["## By number of gene links of the compound", gb.to_markdown(), ""]
    fb = P.groupby("fold").agg(positives=("compound", "size"), MRR_avail9=("rr_avail9", "mean"),
                               H100_avail9=("h100_avail9", "mean"), H100_degcg=("h100_degcg", "mean"),
                               largest_cluster=("cluster_size", "max")).round(3)
    md += ["## By fold (largest similarity cluster in the fold's test set)", fb.to_markdown(), ""]
    (out_dir / "cold_compound_summary.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    nodes, edges = load_hetionet(a.data_dir)
    run(HetGraph(nodes, edges), a.repeats, Path(a.out))