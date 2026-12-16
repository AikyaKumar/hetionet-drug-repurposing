"""Candidate drugs for diseases with NO known treatment in Hetionet (hypotheses, not recommendations).

python -m hetrepurpose.run_candidates --data-dir data --top 20 --out results

Model: logistic regression, cold-trained (each training disease's own treats edges hidden when its features
are built), trained on all 77 treated diseases; C fixed at 1.0 as in case_study. Two score sets:
  m12       the 10 original metapaths + location & symptom similarity (CtDlAlD, CtDpSpD)   [main ranking]
  transfer  CtDrD, CtDlAlD, CtDpSpD only                                                    [robustness check]
Each candidate gets a tier that says what the evidence is:
  A  the compound treats a disease that RESEMBLES the target disease (DrD)
  B  the compound treats a disease that shares anatomy or symptoms with the target (no DrD link)
  C  no treated disease links the compound to the target (the compound has no known treatment, or none that
     resembles the target or shares anatomy/symptoms); ranked by gene-based paths only (lowest confidence)
Palliates pairs are never listed. Scores are not probabilities.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .baselines import logreg, sample_negatives
from .graph import HetGraph, load_hetionet
from .metapaths import EXTRA_SIM, METAPATHS
from .run_cold_disease import crossfit_features
from .splits import cpd_matrix, ctd_pairs, pair_matrix

TRANSFER = ["CtDrD", "CtDlAlD", "CtDpSpD"]
HEADER = """# Candidate treatments for diseases with no known treatment in Hetionet

**These are computational hypotheses for expert review. They are not clinical recommendations.**

- Scores come from a logistic regression and are not probabilities. A high rank means the graph supports the link, not that the drug works.
- Tier A: the compound treats a disease that resembles the target. Tier B: it treats a disease sharing anatomy or symptoms. Tier C: no known treatment of the compound is linked to the target disease; only gene-based evidence (the table also shows how many treatments the compound has). Treat tier C as low confidence.
- Known artifacts to check before believing a candidate: hub compounds that reach many diseases through one well-connected disease; shared metabolism genes (for example CYP enzymes) that are not a disease mechanism; compounds that hit the right target but may not reach the tissue (for example the blood-brain barrier); and Hetionet relations have no direction, so a top candidate can be a contraindication.
- In disease-cold evaluation the model works best for well-studied diseases and for compounds that already treat something. See the reliability results.
"""


def _bool(g, rel, shape):
    return (g.matrix(rel) > 0).toarray() if rel in g.rel else np.zeros(shape, dtype=bool)


def run(g: HetGraph, out_dir: Path, top: int = 20, C: float = 1.0, seed: int = 0):
    nC, nD = g.n("Compound"), g.n("Disease")
    c_all, d_all = ctd_pairs(g)
    cpd = cpd_matrix(g, (nC, nD))
    known = pair_matrix((nC, nD), c_all, d_all) | cpd
    treated = np.unique(d_all)
    untreated = np.setdiff1d(np.arange(nD), treated)
    if len(untreated) == 0:
        raise SystemExit("no untreated diseases")
    tr = np.arange(len(c_all))
    F_warm, F_cold, names = crossfit_features(g, d_all, tr, treated, len(c_all), seed,
                                              drop_self_walk=True, extra=True)
    col = {n: i for i, n in enumerate(names)}
    sets = {"m12": [n for n in list(METAPATHS) + list(EXTRA_SIM) if n in col],
            "transfer": [n for n in TRANSFER if n in col]}
    col_ok = np.zeros(nD, dtype=bool)
    col_ok[treated] = True
    pos_flat = np.ravel_multi_index((c_all, d_all), (nC, nD))
    neg_flat = sample_negatives(known | ~col_ok[None, :], 10 * len(pos_flat), seed)
    scores, models = {}, {}
    for label, cols in sets.items():
        ix = [col[n] for n in cols]
        K = len(ix)
        idx = np.r_[pos_flat, neg_flat]
        y = np.r_[np.ones(len(pos_flat)), np.zeros(len(neg_flat))]
        clf = logreg(C)().fit(F_cold[..., ix].reshape(-1, K)[idx], y)
        S = np.full((nC, nD), -np.inf)
        S[:, untreated] = clf.predict_proba(F_warm[:, untreated][..., ix].reshape(-1, K))[:, 1].reshape(nC, len(untreated))
        scores[label], models[label] = S, (clf, ix, cols)
    S12, ST = scores["m12"], scores["transfer"]
    S12 = np.where(cpd, -np.inf, S12)                      # palliates pairs are never candidates
    rank_tr = np.zeros((nC, nD), dtype=int)
    for d in untreated:
        order = np.argsort(-np.where(cpd[:, d], -np.inf, ST[:, d]), kind="stable")
        rank_tr[order, d] = np.arange(1, nC + 1)

    # evidence structures
    DrD = _bool(g, "DrD", (nD, nD))
    np.fill_diagonal(DrD, False)
    A = _bool(g, "DlA", (nD, max(g.n("Anatomy"), 1)) if "Anatomy" in g.ids else (nD, 1))
    Sy = _bool(g, "DpS", (nD, max(g.n("Symptom"), 1)) if "Symptom" in g.ids else (nD, 1))
    wA, wS = 1.0 / np.maximum(A.sum(0), 1), 1.0 / np.maximum(Sy.sum(0), 1)
    CbG = _bool(g, "CbG", (nC, 1)) if "CbG" in g.rel else None
    DaG = _bool(g, "DaG", (nD, 1)) if "DaG" in g.rel else None
    treats_of = {c: [] for c in range(nC)}
    for c, d in zip(c_all, d_all):
        treats_of[int(c)].append(int(d))
    deg_c = np.bincount(c_all, minlength=nC)
    clf12, ix12, cols12 = models["m12"]
    rows = []
    for d in untreated:
        order = np.argsort(-S12[:, d], kind="stable")[:top]
        for r, c in enumerate(order, 1):
            best = []
            for d2 in treats_of[int(c)]:
                if d2 == d:
                    continue
                sh_a, sh_s = np.flatnonzero(A[d] & A[d2]), np.flatnonzero(Sy[d] & Sy[d2])
                wt = wA[sh_a].sum() + wS[sh_s].sum()
                if DrD[d, d2] or wt > 0:
                    best.append((bool(DrD[d, d2]), wt, d2, sh_a, sh_s))
            best.sort(key=lambda t: (t[0], t[1]), reverse=True)
            tier = "A" if any(b[0] for b in best) else ("B" if best else "C")
            ev = []
            for is_drd, wt, d2, sh_a, sh_s in best[:3]:
                bits = (["resembles"] if is_drd else [])
                if len(sh_s):
                    bits.append("symptoms: " + ", ".join(g.name("Symptom", int(i)) for i in sh_s[np.argsort(-wS[sh_s])][:2]))
                if len(sh_a):
                    bits.append("anatomy: " + ", ".join(g.name("Anatomy", int(i)) for i in sh_a[np.argsort(-wA[sh_a])][:2]))
                ev.append(f"{g.name('Disease', d2)} ({'; '.join(bits)})")
            genes = []
            if CbG is not None and DaG is not None:
                genes = np.flatnonzero(CbG[c] & DaG[d])
            x = F_warm[c, d][ix12].reshape(1, -1)
            contrib = clf12[-1].coef_[0] * clf12[0].transform(x)[0]
            topf = [f"{cols12[j]} ({contrib[j]:+.2f})" for j in np.argsort(-contrib)[:3] if contrib[j] > 0]
            rows.append({"disease_id": g.ids["Disease"][d], "disease": g.name("Disease", d), "rank": r,
                         "compound_id": g.ids["Compound"][c], "compound": g.name("Compound", c),
                         "score_m12": round(float(S12[c, d]), 4), "rank_transfer_model": int(rank_tr[c, d]),
                         "tier": tier, "compound_known_treatments": int(deg_c[c]),
                         "shared_genes": len(genes),
                         "example_genes": ", ".join(g.name("Gene", int(i)) for i in genes[:3]),
                         "top_features": "; ".join(topf), "evidence": " | ".join(ev)})
    C_df = pd.DataFrame(rows)
    gene_links = np.zeros(nD, dtype=int)
    for me in ("DaG", "DuG", "DdG"):
        if me in g.rel:
            gene_links += np.bincount(g.rel[me].src, minlength=nD)
    summ = []
    for d in untreated:
        sub = C_df[C_df.disease_id == g.ids["Disease"][d]]
        summ.append({"disease": g.name("Disease", d), "treated_diseases_resembling_it": int((DrD[d] & col_ok).sum()),
                     "gene_links": int(gene_links[d]), "tier_A_in_top": int((sub.tier == "A").sum()),
                     "tier_B_in_top": int((sub.tier == "B").sum()), "tier_C_in_top": int((sub.tier == "C").sum()),
                     "top_compound": sub.compound.iloc[0], "top_tier": sub.tier.iloc[0]})
    S_df = pd.DataFrame(summ).sort_values(["tier_A_in_top", "treated_diseases_resembling_it"], ascending=False)
    out_dir.mkdir(parents=True, exist_ok=True)
    C_df.to_csv(out_dir / "candidates_untreated.csv", index=False)
    S_df.to_csv(out_dir / "candidates_untreated_summary.csv", index=False)
    md = [HEADER, f"## Overview: {len(untreated)} diseases without a known treatment (top {top} per disease)",
          S_df.to_markdown(index=False), ""]
    for dname in S_df.disease:
        sub = C_df[C_df.disease == dname].head(10)
        md += [f"### {dname}", sub[["rank", "compound", "tier", "score_m12", "rank_transfer_model", "evidence"]]
               .to_markdown(index=False), ""]
    (out_dir / "candidates_untreated.md").write_text("\n".join(md))
    print(S_df.head(15).to_string(index=False))
    print(f"\n{len(C_df)} candidates for {len(untreated)} diseases written to {out_dir}")
    return C_df, S_df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--top", type=int, default=20)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    nodes, edges = load_hetionet(a.data_dir)
    run(HetGraph(nodes, edges), Path(a.out), a.top)