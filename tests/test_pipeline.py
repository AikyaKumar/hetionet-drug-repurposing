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


def test_kfold_disease_splits_cover_every_disease_once():
    from hetrepurpose.splits import kfold_disease_splits
    nodes, edges = _graph()
    g = HetGraph(nodes, edges)
    c, d = ctd_pairs(g)
    seen = []
    for fold, tr_d, va_d, te_d in kfold_disease_splits(d, repeat=0, k=5):
        assert not (set(tr_d) & set(te_d)) and not (set(va_d) & set(te_d)) and not (set(tr_d) & set(va_d))
        assert set(tr_d) | set(va_d) | set(te_d) == set(np.unique(d))
        seen += list(te_d)
    assert sorted(seen) == sorted(np.unique(d))


def test_permute_treats_keeps_degrees_and_changes_edges():
    from hetrepurpose.permute import permute_treats
    nodes, edges = _graph()
    g = HetGraph(nodes, edges)
    c0, d0 = ctd_pairs(g)
    gp = permute_treats(g, seed=1)
    c, d = ctd_pairs(gp)
    nC, nD = g.n("Compound"), g.n("Disease")
    assert np.array_equal(np.bincount(c, minlength=nC), np.bincount(c0, minlength=nC))
    assert np.array_equal(np.bincount(d, minlength=nD), np.bincount(d0, minlength=nD))
    assert len(set(zip(c.tolist(), d.tolist()))) == len(c)            # no duplicate edges
    assert np.mean([(a, b) in set(zip(c0.tolist(), d0.tolist())) for a, b in zip(c, d)]) < 0.5
    assert "CtD" in g.rel and np.array_equal(ctd_pairs(g)[1], d0)      # original graph untouched
    assert np.array_equal(gp.rel["CpD"].src, g.rel["CpD"].src)         # palliates untouched


def test_degree_features_use_only_kept_edges():
    nodes, edges = _graph()
    g = HetGraph(nodes, edges)
    c, d = ctd_pairs(g)
    tr, va, te = split_edges(len(c), seed=0)
    keep = np.zeros(len(c), dtype=bool)
    keep[tr] = True
    F, n = metapath_features(g, keep, drop_self_walk=True, extra=True, degree=True)
    assert n[-2:] == ["degCtD", "degCG"]
    k = n.index("degCtD")
    nC = g.n("Compound")
    assert np.allclose(F[:, 0, k], np.log1p(np.bincount(c[tr], minlength=nC)))   # kept (training) edges only
    assert np.allclose(F[:, :, k], F[:, :1, k])                                  # constant across diseases
    F0, n0 = metapath_features(g, keep, drop_self_walk=True, extra=True)
    assert np.allclose(F[..., :len(n0)], F0)                                     # other features unchanged
    keep_all = np.ones(len(c), dtype=bool)
    Fa, na = metapath_features(g, keep_all, degree=True)
    assert Fa[:, 0, na.index("degCtD")].sum() > F[:, 0, k].sum()                                  # unmasked would count held-out edges


def _hide_diseases(g, ds):
    import copy
    from hetrepurpose.graph import Relation
    r = g.rel["CtD"]
    keep = ~np.isin(r.dst, ds)
    g2 = copy.copy(g)
    g2.rel = dict(g.rel)
    g2.rel["CtD"] = Relation(r.src_kind, r.dst_kind, r.src[keep], r.dst[keep])
    return g2


def test_candidates_for_untreated_diseases(tmp_path):
    from hetrepurpose.run_candidates import run
    nodes, edges = _graph()
    g_full = HetGraph(nodes, edges)
    c0, d0 = ctd_pairs(g_full)
    hidden = np.array([0, 1, 2, 3, 4])
    g = _hide_diseases(g_full, hidden)
    C_df, S_df = run(g, tmp_path, top=20)
    assert set(C_df.disease_id) == {g.ids["Disease"][i] for i in hidden}          # only untreated diseases
    assert (C_df.groupby("disease_id")["rank"].apply(lambda s: list(s) == list(range(1, 21)))).all()
    cpd = cpd_matrix(g, (g.n("Compound"), g.n("Disease")))
    ci = C_df.compound_id.map(g.index).to_numpy()
    di = C_df.disease_id.map(g.index).to_numpy()
    assert not cpd[ci, di].any()                                                  # palliates never listed
    assert (C_df[C_df.tier == "C"].evidence == "").all()                          # tier C = no transfer evidence
    assert (C_df[C_df.tier != "C"].evidence != "").all()                          # tier A/B always show evidence
    assert (C_df[C_df.tier != "C"].compound_known_treatments > 0).all()
    # planted structure: hidden true treatments should rank well above chance (top 100 of 300 compounds)
    hit, chance = [], []
    for d in hidden:
        true_c = set(c0[d0 == d].tolist())
        sub = C_df[C_df.disease_id == g.ids["Disease"][d]]
        hit.append(np.mean([g.index[x] in true_c for x in sub.compound_id]))
        chance.append(len(true_c) / g.n("Compound"))
    assert np.mean(hit) > 2.5 * np.mean(chance)                                   # precision@20 well above chance


def test_compound_kfold_covers_every_compound_once_and_keeps_similar_compounds_together():
    from hetrepurpose.splits import compound_clusters, kfold_compound_splits
    nodes, edges = _graph()
    g = HetGraph(nodes, edges)
    c, d = ctd_pairs(g)
    treated, cluster_of = compound_clusters(g, c)
    A = ((g.matrix("CrC") + g.matrix("CrC").T) > 0).toarray()
    seen = []
    for fold, tr_c, va_c, te_c in kfold_compound_splits(c, cluster_of, repeat=0, k=5):
        assert not (set(tr_c) & set(te_c)) and not (set(va_c) & set(te_c)) and not (set(tr_c) & set(va_c))
        assert set(tr_c) | set(va_c) | set(te_c) == set(treated)
        other = np.concatenate([tr_c, va_c])
        assert not A[np.ix_(te_c, other)].any()          # no CrC edge between a test compound and a training/validation one
        seen += list(te_c)
    assert sorted(seen) == sorted(treated)


def test_compound_cold_features_have_no_own_treats_paths():
    from hetrepurpose.run_cold_compound import crossfit_features_by_compound
    from hetrepurpose.splits import compound_clusters, kfold_compound_splits
    nodes, edges = _graph()
    g = HetGraph(nodes, edges)
    c, d = ctd_pairs(g)
    treated, cluster_of = compound_clusters(g, c)
    fold, tr_c, va_c, te_c = next(kfold_compound_splits(c, cluster_of, repeat=0, k=5))
    tr = np.flatnonzero(np.isin(c, tr_c))
    F_warm, F_cold, names = crossfit_features_by_compound(g, c, cluster_of, tr, tr_c, len(c), seed=0,
                                                          drop_self_walk=True, extra=True)
    for n in ("CtDrD", "CtDlAlD", "CtDpSpD"):
        k = names.index(n)
        assert np.all(F_warm[te_c, :, k] == 0) and np.all(F_warm[va_c, :, k] == 0)   # held-out compounds
        assert np.all(F_cold[tr_c, :, k] == 0)                                       # cross-fitted training compounds
        assert np.any(F_warm[tr_c, :, k] > 0)                                        # warm training features see own edges
    k = names.index("CrCtD")
    assert np.all(F_warm[te_c, :, k] == 0)      # by design: every treated near-duplicate of a test compound is held out too
    k = names.index("CcSEcCtD")
    assert np.any(F_warm[te_c, :, k] > 0)       # transfer through shared side effects with other treated compounds works