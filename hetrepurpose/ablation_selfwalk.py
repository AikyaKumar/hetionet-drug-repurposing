"""Phase 0 audit: does the CcSEcCtD self-walk inflate training features, and which features matter?

python -m hetrepurpose.ablation_selfwalk --data-dir data --seeds 5 --out results

Variants (same splits, same models as run_baselines):
  current               original features (self-walk allowed)
  no self-walk          CcSEcCtD without the C'==C term
  no self-walk, no up/down   ... and without CuGdD, CdGuD, CuGuD, CdGdD
  gene-only             no treats-based features (CrCtD, CtDrD, CcSEcCtD): uses biology only
Also prints the mean CcSEcCtD feature at training vs test positives (the inflation check).
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .baselines import run_all
from .graph import HetGraph, load_hetionet
from .metapaths import metapath_features
from .splits import cpd_matrix, ctd_pairs, pair_matrix, split_edges

UPDOWN = ["CuGdD", "CdGuD", "CuGuD", "CdGdD"]
TREATS = ["CrCtD", "CtDrD", "CcSEcCtD"]


def _subset(F, names, drop):
    keep = [i for i, n in enumerate(names) if n not in drop]
    return F[..., keep], [names[i] for i in keep]


def run(g: HetGraph, seeds: int, out_dir: Path):
    nC, nD = g.n("Compound"), g.n("Disease")
    c_all, d_all = ctd_pairs(g)
    cpd = cpd_matrix(g, (nC, nD))
    known = pair_matrix((nC, nD), c_all, d_all) | cpd
    rows, infl = [], []
    for seed in range(seeds):
        tr, va, te = split_edges(len(c_all), seed)
        keep = np.zeros(len(c_all), dtype=bool)
        keep[tr] = True
        pairs = lambda idx: (c_all[idx], d_all[idx])
        train_known = pair_matrix((nC, nD), *pairs(tr)) | cpd
        F_cur, names = metapath_features(g, keep)
        F_ns, _ = metapath_features(g, keep, drop_self_walk=True)
        k = names.index("CcSEcCtD")
        for label, F in (("current", F_cur), ("no self-walk", F_ns)):
            infl.append({"seed": seed, "variant": label,
                         "mean CcSEcCtD, train positives": float(F[(*pairs(tr), k)].mean()),
                         "mean CcSEcCtD, test positives": float(F[(*pairs(te), k)].mean()),
                         "mean CcSEcCtD, all pairs": float(F[..., k].mean())})
        variants = {
            "current": (F_cur, names),
            "no self-walk": (F_ns, names),
            "no self-walk, no up/down": _subset(F_ns, names, UPDOWN),
            "gene-only (no treats-based)": _subset(F_ns, names, TREATS),
        }
        for label, (F, nm) in variants.items():
            res = run_all(F, nm, pairs(tr), pairs(va), pairs(te), known, train_known, seed)
            for method, m in res.items():
                if method.startswith(("logistic", "gradient")):
                    rows.append({"seed": seed, "variant": label, "n_features": len(nm),
                                 "method": method.split(" (")[0], **m})
        print(f"seed {seed} done", flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "ablation_selfwalk_per_seed.csv", index=False)
    metrics = ["AUROC", "AUPRC", "MRR", "Hits@10", "Hits@50", "Hits@100"]
    agg = df.groupby(["method", "variant", "n_features"])[metrics].agg(["mean", "std"])
    table = pd.DataFrame({m: agg[m]["mean"].map("{:.3f}".format) + " ± " + agg[m]["std"].map("{:.3f}".format) for m in metrics})
    table.to_csv(out_dir / "ablation_selfwalk_summary.csv")
    ti = pd.DataFrame(infl).groupby("variant").mean(numeric_only=True).drop(columns="seed").round(3)
    ti.to_csv(out_dir / "ablation_selfwalk_inflation.csv")
    (out_dir / "ablation_selfwalk_summary.md").write_text(table.to_markdown() + "\n\n" + ti.to_markdown())
    print(table.to_string()); print(); print(ti.to_string())
    return table, ti


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    nodes, edges = load_hetionet(a.data_dir)
    run(HetGraph(nodes, edges), a.seeds, Path(a.out))