"""Draw the four figures for the README and portfolio from the result files in results/.

python -m hetrepurpose.make_figures --results results --out docs/figures

Reads (all written by the experiment scripts):
  baselines_summary.csv                          random-split baselines (run_baselines)
  degree/cold_reliability_per_pair.csv           disease-cold ranks (run_cold_reliability); falls back to results/
  cold_compound_per_pair.csv                     compound-cold ranks (run_cold_compound)
  permutation_gain_over_popularity.csv           shuffled-label control (run_permutation_test)
A figure is skipped, with a message, if its input file is missing.
Hits@K here means: the true drug is among the top K of all compounds ranked for that disease.
"""
import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COL = {"random": "#b8b8b8", "baseline": "#e0a458", "model": "#2f6f9f", "real": "#2f6f9f", "perm": "#c8553d"}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 120})


def _mean(s):
    return float(str(s).split("±")[0])


def _macro(P, unit, model):
    r = P[f"rank_{model}"]
    d = pd.DataFrame({"u": P[unit], "rr": 1.0 / r, "h10": (r <= 10) * 1.0, "h100": (r <= 100) * 1.0})
    return d.groupby("u").mean().mean()


def _find(res: Path, *names):
    for n in names:
        p = res / n
        if p.exists():
            return p
    return None


def fig_ladder(res, out, n_comp):
    pb = _find(res, "baselines_summary.csv")
    pd_ = _find(res, "degree/cold_reliability_per_pair.csv", "cold_reliability_per_pair.csv")
    pc = _find(res, "cold_compound_per_pair.csv")
    if not (pb and pd_ and pc):
        print("skip fig1_evaluation_ladder: need baselines_summary.csv, cold_reliability_per_pair.csv, cold_compound_per_pair.csv")
        return
    B = pd.read_csv(pb).set_index("method")
    warm = {k: {"Hits@10": _mean(B.loc[m, "Hits@10"]), "Hits@100": _mean(B.loc[m, "Hits@100"])}
            for k, m in (("random", "random"), ("baseline", "popularity"), ("model", "logistic regression, all metapaths"))}
    D = pd.read_csv(pd_)
    md, bd = _macro(D, "disease", "m12"), _macro(D, "disease", "pop")
    dis = {"random": {"Hits@10": 10 / n_comp, "Hits@100": 100 / n_comp},
           "baseline": {"Hits@10": bd.h10, "Hits@100": bd.h100}, "model": {"Hits@10": md.h10, "Hits@100": md.h100}}
    C = pd.read_csv(pc)
    mc, bc, rc = _macro(C, "compound", "avail9"), _macro(C, "compound", "degcg"), _macro(C, "compound", "rand")
    com = {"random": {"Hits@10": rc.h10, "Hits@100": rc.h100},
           "baseline": {"Hits@10": bc.h10, "Hits@100": bc.h100}, "model": {"Hits@10": mc.h10, "Hits@100": mc.h100}}
    groups = ["Random split\n(known drugs, known diseases)", "Unseen diseases\n(cold disease)", "Unseen drug families\n(cold compound)"]
    base_lbl = ["popularity", "popularity", "gene-link count"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=False)
    for ax, met in zip(axes, ("Hits@10", "Hits@100")):
        x = np.arange(3)
        for j, (key, lab) in enumerate((("random", "random"), ("baseline", "simple baseline"), ("model", "model"))):
            vals = [warm[key][met], dis[key][met], com[key][met]]
            bars = ax.bar(x + (j - 1) * 0.26, vals, 0.26, color=COL[key], label=lab)
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center", fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{g}\nbaseline: {b}" for g, b in zip(groups, base_lbl)], fontsize=8)
        ax.set_title(f"{met}: true drug in the top {met.split('@')[1]} of {n_comp:,} compounds")
        ax.set_ylim(0, 1.0)
    axes[0].legend(frameon=False, loc="upper right")
    fig.suptitle("Accuracy falls as the test gets more realistic, but stays above the baselines", y=1.02, fontsize=11)
    fig.text(0.5, -0.04, "Averaging differs by row (by pair, by disease, by compound), so compare the pattern, not exact gaps. "
             "Random for unseen diseases is K / number of compounds.", ha="center", fontsize=7.5, color="#555")
    fig.tight_layout()
    fig.savefig(out / "fig1_evaluation_ladder.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote fig1_evaluation_ladder.png")


def fig_permutation(res, out):
    p = _find(res, "permutation_gain_over_popularity.csv")
    if not p:
        print("skip fig2_permutation: need permutation_gain_over_popularity.csv")
        return
    G = pd.read_csv(p)
    G["perm_mean"] = G["gain over popularity, permuted"].map(_mean)
    G["perm_sd"] = G["gain over popularity, permuted"].map(lambda s: float(str(s).split("±")[1]))
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, met in zip(axes, ("Hits@10", "MRR")):
        sub = G[G.metric == met].reset_index(drop=True)
        x = np.arange(len(sub))
        ax.bar(x - 0.18, sub["gain over popularity, real"], 0.36, color=COL["real"], label="real labels")
        ax.bar(x + 0.18, sub["perm_mean"], 0.36, yerr=sub["perm_sd"], color=COL["perm"], label="shuffled labels (same degrees)", capsize=3)
        ax.axhline(0, color="#333", lw=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(sub["model"])
        ax.set_title(f"Gain over popularity, {met}")
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Gain over popularity with real labels vs labels shuffled with the same degrees", y=1.03, fontsize=11)
    fig.text(0.5, -0.04, "Error bars: standard deviation over the shuffles. The real-label bars are one run; their intervals are in Figure 4.",
             ha="center", fontsize=7.5, color="#555")
    fig.tight_layout()
    fig.savefig(out / "fig2_permutation.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote fig2_permutation.png")


def fig_by_degree(res, out):
    p = _find(res, "degree/cold_reliability_per_pair.csv", "cold_reliability_per_pair.csv")
    if not p:
        print("skip fig3_by_compound_degree: need cold_reliability_per_pair.csv")
        return
    P = pd.read_csv(p)
    P["bin"] = pd.cut(P["compound_train_degree"], [-1, 0, 1, 4, 10**6], labels=["0", "1", "2-4", "5+"])
    share = P["bin"].value_counts(normalize=True).reindex(["0", "1", "2-4", "5+"])
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, (met, f) in zip(axes, (("MRR", lambda r: 1.0 / r), ("Hits@10", lambda r: (r <= 10) * 1.0))):
        for j, (m, lab, c) in enumerate((("pop", "popularity", COL["baseline"]), ("m12", "model", COL["model"]))):
            v = P.groupby("bin", observed=True)[f"rank_{m}"].apply(lambda r: f(r).mean()).reindex(["0", "1", "2-4", "5+"])
            ax.bar(np.arange(4) + (j - 0.5) * 0.36, v.values, 0.36, color=c, label=lab)
        ax.set_xticks(np.arange(4))
        ax.set_xticklabels([f"{b}\n({s:.0%} of cases)" for b, s in share.items()], fontsize=8)
        ax.set_xlabel("treatments the compound already has in training")
        ax.set_title(met)
    axes[0].legend(frameon=False)
    fig.suptitle("Unseen diseases: results by how many treatments the compound already has", y=1.03, fontsize=11)
    fig.text(0.5, -0.05, "Popularity cannot rank compounds that have no treatment in training, so its bars are near zero there. "
             "Averaged over held-out pairs.", ha="center", fontsize=7.5, color="#555")
    fig.tight_layout()
    fig.savefig(out / "fig3_by_compound_degree.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote fig3_by_compound_degree.png")


def fig_forest(res, out, n_boot=5000):
    p = _find(res, "degree/cold_reliability_per_pair.csv", "cold_reliability_per_pair.csv")
    if not p:
        print("skip fig4_paired_differences: need cold_reliability_per_pair.csv")
        return
    P = pd.read_csv(p)
    comps = [("m12", "pop"), ("transfer", "pop"), ("m10", "pop"), ("m12", "m10"), ("m12d", "m12")]
    comps = [(a, b) for a, b in comps if f"rank_{a}" in P and f"rank_{b}" in P]
    rng = np.random.RandomState(0)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for ax, (met, f) in zip(axes, (("MRR", lambda r: 1.0 / r), ("Hits@10", lambda r: (r <= 10) * 1.0))):
        for i, (a, b) in enumerate(comps):
            d = (P.assign(v=f(P[f"rank_{a}"]) - f(P[f"rank_{b}"])).groupby("disease")["v"].mean()).to_numpy()
            boots = [d[rng.randint(0, len(d), len(d))].mean() for _ in range(n_boot)]
            lo, hi = np.percentile(boots, [2.5, 97.5])
            ax.plot([lo, hi], [i, i], color=COL["model"], lw=2)
            ax.plot(d.mean(), i, "o", color=COL["model"])
        ax.axvline(0, color="#333", lw=0.8)
        ax.set_yticks(range(len(comps)))
        ax.set_yticklabels([f"{a} vs {b}" for a, b in comps])
        ax.set_title(f"Per-disease difference in {met} (95% interval)")
    axes[0].invert_yaxis()   # shared y axis: invert once so the first comparison is on top
    fig.suptitle("Per-disease gains over popularity and over simpler feature sets", y=1.03, fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "fig4_paired_differences.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote fig4_paired_differences.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="docs/figures")
    ap.add_argument("--n-compounds", type=int, default=1552)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res = Path(a.results)
    fig_ladder(res, out, a.n_compounds)
    fig_permutation(res, out)
    fig_by_degree(res, out)
    fig_forest(res, out)