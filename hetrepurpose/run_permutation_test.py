"""Degree-preserving permutation test in the disease-cold setting.

python -m hetrepurpose.run_permutation_test --data-dir data --perms 3 --out results

Real run: disease-level 5-fold (every treated disease held out once), as in run_cold_reliability.
Permuted runs: the treats edges are first rewired at random with every compound's and disease's number of
treats edges unchanged, then the SAME pipeline is run. Popularity (compound degree) is unaffected by the
rewiring, so it shows what degree alone can do. A model that only exploits degree keeps its score under
permutation; a model that uses specific compound-disease associations falls toward popularity.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .graph import HetGraph, load_hetionet
from .permute import permute_treats
from .run_cold_reliability import MODS, collect
from .splits import ctd_pairs


def macro(P):
    out = {}
    for k in MODS:
        rr = (1.0 / P[f"rank_{k}"]).groupby(P["disease"]).mean()
        h10 = (P[f"rank_{k}"] <= 10).astype(float).groupby(P["disease"]).mean()
        h100 = (P[f"rank_{k}"] <= 100).astype(float).groupby(P["disease"]).mean()
        out[k] = {"MRR": rr.mean(), "Hits@10": h10.mean(), "Hits@100": h100.mean()}
    return out


def run(g: HetGraph, perms: int, out_dir: Path):
    c0, d0 = ctd_pairs(g)
    nD = g.n("Disease")
    orig = set((c0.astype(np.int64) * nD + d0).tolist())
    print("real data", flush=True)
    real = macro(collect(g, 1, verbose=False))
    perm = []
    for p in range(perms):
        gp = permute_treats(g, seed=p)
        c, d = ctd_pairs(gp)
        assert np.array_equal(np.bincount(c, minlength=g.n("Compound")), np.bincount(c0, minlength=g.n("Compound")))
        assert np.array_equal(np.bincount(d, minlength=nD), np.bincount(d0, minlength=nD))
        changed = 1 - np.mean([int(a) * nD + int(b) in orig for a, b in zip(c, d)])
        print(f"permutation {p}: degrees preserved, {changed:.1%} of treats edges differ from the real ones", flush=True)
        perm.append(macro(collect(gp, 1, verbose=False)))
    rows = []
    for k in MODS:
        row = {"model": k}
        for m in ("MRR", "Hits@10", "Hits@100"):
            v = np.array([x[k][m] for x in perm])
            row[f"{m} real"] = round(real[k][m], 3)
            row[f"{m} permuted"] = f"{v.mean():.3f} ± {v.std():.3f}"
        rows.append(row)
    T = pd.DataFrame(rows)
    gain = []
    for k in ("m10", "m12", "transfer"):
        for m in ("MRR", "Hits@10"):
            g_real = real[k][m] - real["pop"][m]
            g_perm = np.array([x[k][m] - x["pop"][m] for x in perm])
            gain.append({"model": k, "metric": m, "gain over popularity, real": round(g_real, 3),
                         "gain over popularity, permuted": f"{g_perm.mean():.3f} ± {g_perm.std():.3f}"})
    G = pd.DataFrame(gain)
    out_dir.mkdir(parents=True, exist_ok=True)
    T.to_csv(out_dir / "permutation_summary.csv", index=False)
    G.to_csv(out_dir / "permutation_gain_over_popularity.csv", index=False)
    text = T.to_markdown(index=False) + "\n\n" + G.to_markdown(index=False)
    (out_dir / "permutation_summary.md").write_text(text)
    print(text)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--perms", type=int, default=3)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    nodes, edges = load_hetionet(a.data_dir)
    run(HetGraph(nodes, edges), a.perms, Path(a.out))