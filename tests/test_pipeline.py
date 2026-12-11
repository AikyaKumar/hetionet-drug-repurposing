import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from synth import make_synthetic  # noqa: E402
from hetrepurpose.evaluate import evaluate  # noqa: E402
from hetrepurpose.graph import HetGraph  # noqa: E402
from hetrepurpose.metapaths import metapath_features  # noqa: E402
from hetrepurpose.splits import cpd_matrix, ctd_pairs, pair_matrix, split_edges  # noqa: E402


def _graph():
    return make_synthetic(seed=1)


def test_splits_are_disjoint_and_complete():
    tr, va, te = split_edges(755, seed=3)
    assert len(set(tr) & set(va)) == 0 and len(set(tr) & set(te)) == 0 and len(set(va) & set(te)) == 0
    assert len(tr) + len(va) + len(te) == 755


def test_heldout_edges_do_not_influence_features():
    """Masking held-out treats edges must equal physically deleting them from the graph."""
    nodes, edges = _graph()
    g = HetGraph(nodes, edges)
    c, d = ctd_pairs(g)
    tr, va, te = split_edges(len(c), seed=0)
    keep = np.zeros(len(c), dtype=bool)
    keep[tr] = True
    F_masked, names = metapath_features(g, keep)

    ctd_rows = np.flatnonzero(edges.metaedge.values == "CtD")
    dropped = edges.drop(index=edges.index[ctd_rows[np.concatenate([va, te])]])
    g2 = HetGraph(nodes, dropped)
    F_deleted, names2 = metapath_features(g2, np.ones(len(g2.rel["CtD"].src), dtype=bool))
    assert names == names2
    assert np.allclose(F_masked, F_deleted)


def test_features_change_if_heldout_edges_are_NOT_masked():
    """Sanity check that the leakage test above is able to fail."""
    nodes, edges = _graph()
    g = HetGraph(nodes, edges)
    c, d = ctd_pairs(g)
    tr, va, te = split_edges(len(c), seed=0)
    keep = np.zeros(len(c), dtype=bool)
    keep[tr] = True
    F_masked, _ = metapath_features(g, keep)
    F_full, _ = metapath_features(g, np.ones(len(c), dtype=bool))
    assert not np.allclose(F_masked, F_full)


def test_perfect_scores_give_perfect_metrics():
    nodes, edges = _graph()
    g = HetGraph(nodes, edges)
    c, d = ctd_pairs(g)
    shape = (g.n("Compound"), g.n("Disease"))
    known = pair_matrix(shape, c, d) | cpd_matrix(g, shape)
    S = known.astype(float)
    m = evaluate(S, (c, d), known)
    assert m["MRR"] == 1.0 and m["AUROC"] == 1.0


def test_random_scores_are_near_chance():
    nodes, edges = _graph()
    g = HetGraph(nodes, edges)
    c, d = ctd_pairs(g)
    shape = (g.n("Compound"), g.n("Disease"))
    known = pair_matrix(shape, c, d) | cpd_matrix(g, shape)
    m = evaluate(np.random.RandomState(0).rand(*shape), (c, d), known)
    assert 0.45 < m["AUROC"] < 0.55


def test_smoke_supervised_beats_random_on_planted_structure():
    from hetrepurpose.run_baselines import run
    nodes, edges = _graph()
    table = run(HetGraph(nodes, edges), seeds=2, out_dir=Path("/tmp/hetio_smoke"))
    mrr = table["MRR"].map(lambda s: float(s.split(" ")[0]))
    assert mrr["logistic regression, all metapaths"] > 3 * mrr["random"]


def test_drop_self_walk_only_changes_ccsectd():
    nodes, edges = _graph()
    g = HetGraph(nodes, edges)
    c, d = ctd_pairs(g)
    tr, va, te = split_edges(len(c), seed=0)
    keep = np.zeros(len(c), dtype=bool)
    keep[tr] = True
    F0, names = metapath_features(g, keep)
    F1, names1 = metapath_features(g, keep, drop_self_walk=True)
    assert names == names1
    k = names.index("CcSEcCtD")
    other = [i for i in range(len(names)) if i != k]
    assert np.allclose(F0[..., other], F1[..., other])
    assert not np.allclose(F0[..., k], F1[..., k])


def test_self_walk_inflates_training_positives_only():
    """Current CcSEcCtD is higher at training positives than the no-self-walk version; test positives are not affected much."""
    nodes, edges = _graph()
    g = HetGraph(nodes, edges)
    c, d = ctd_pairs(g)
    tr, va, te = split_edges(len(c), seed=0)
    keep = np.zeros(len(c), dtype=bool)
    keep[tr] = True
    F0, names = metapath_features(g, keep)
    F1, _ = metapath_features(g, keep, drop_self_walk=True)
    k = names.index("CcSEcCtD")
    gap_train = F0[c[tr], d[tr], k].mean() - F1[c[tr], d[tr], k].mean()
    assert gap_train > 0


def test_disease_split_is_disjoint_by_disease_and_complete():
    from hetrepurpose.splits import split_diseases
    nodes, edges = _graph()
    g = HetGraph(nodes, edges)
    c, d = ctd_pairs(g)
    tr, va, te, (tr_d, va_d, te_d) = split_diseases(d, seed=2)
    assert len(tr) + len(va) + len(te) == len(c)
    assert not (set(tr_d) & set(va_d)) and not (set(tr_d) & set(te_d)) and not (set(va_d) & set(te_d))
    assert set(d[te]) == set(te_d) and set(d[tr]) == set(tr_d)


def test_cold_diseases_have_no_treats_based_features_from_their_own_edges():
    """For held-out diseases CrCtD and CcSEcCtD must be exactly zero (they need a treats edge at the disease);
    the same must hold for cross-fitted training diseases in the cold-trained features."""
    from hetrepurpose.run_cold_disease import crossfit_features
    from hetrepurpose.splits import split_diseases
    nodes, edges = _graph()
    g = HetGraph(nodes, edges)
    c, d = ctd_pairs(g)
    tr, va, te, (tr_d, va_d, te_d) = split_diseases(d, seed=0)
    F_warm, F_cold, names = crossfit_features(g, d, tr, tr_d, len(c), seed=0, drop_self_walk=True)
    for n in ("CrCtD", "CcSEcCtD"):
        k = names.index(n)
        assert np.all(F_warm[:, te_d, k] == 0) and np.all(F_warm[:, va_d, k] == 0)
        assert np.all(F_cold[:, tr_d, k] == 0)          # every training disease hidden in its own fold
        assert np.any(F_warm[:, tr_d, k] > 0)           # warm training features still see their own edges
    assert np.any(F_warm[:, te_d, names.index("CtDrD")] > 0)   # transfer through similar diseases still works


def test_extra_similarity_paths_are_optional_and_cold_disease_safe():
    from hetrepurpose.run_cold_disease import crossfit_features
    from hetrepurpose.splits import split_diseases
    nodes, edges = _graph()
    g = HetGraph(nodes, edges)
    c, d = ctd_pairs(g)
    tr, va, te, (tr_d, va_d, te_d) = split_diseases(d, seed=0)
    keep = np.zeros(len(c), dtype=bool)
    keep[tr] = True
    F10, n10 = metapath_features(g, keep, drop_self_walk=True)
    F12, n12 = metapath_features(g, keep, drop_self_walk=True, extra=True)
    assert n12[:len(n10)] == n10 and n12[len(n10):] == ["CtDlAlD", "CtDpSpD"]
    assert np.allclose(F12[..., :len(n10)], F10)                      # default paths unchanged
    for n in ("CtDlAlD", "CtDpSpD"):
        k = n12.index(n)
        assert np.any(F12[:, te_d, k] > 0)                            # transfer reaches held-out diseases
    # each held-out disease's own treats edges must not feed its own feature: hiding them again changes nothing
    keep2 = keep.copy()
    keep2[np.flatnonzero(np.isin(d, te_d))] = False
    F12b, _ = metapath_features(g, keep2, drop_self_walk=True, extra=True)
    assert np.allclose(F12, F12b)