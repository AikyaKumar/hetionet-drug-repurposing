import numpy as np


def ctd_pairs(g):
    r = g.rel["CtD"]
    return r.src, r.dst


def split_edges(n_edges: int, seed: int, frac=(0.8, 0.1, 0.1)):
    """Random train/val/test split of the Compound-treats-Disease edges (by edge)."""
    perm = np.random.RandomState(seed).permutation(n_edges)
    n_tr, n_va = int(frac[0] * n_edges), int(frac[1] * n_edges)
    return perm[:n_tr], perm[n_tr:n_tr + n_va], perm[n_tr + n_va:]


def pair_matrix(shape, c, d):
    M = np.zeros(shape, dtype=bool)
    M[c, d] = True
    return M


def cpd_matrix(g, shape):
    """Palliates edges: not used as features; excluded from negatives and from ranking candidates."""
    if "CpD" not in g.rel:
        return np.zeros(shape, dtype=bool)
    r = g.rel["CpD"]
    return pair_matrix(shape, r.src, r.dst)


def split_diseases(d_all, seed: int, frac=(0.7, 0.1, 0.2)):
    """Disease-cold split (S3): whole diseases go to train / val / test, with ALL their treats edges.

    Returns (train_edge_idx, val_edge_idx, test_edge_idx, (train_dis, val_dis, test_dis)).
    Only diseases that have at least one treats edge are split (the other diseases carry no labels).
    """
    rng = np.random.RandomState(seed)
    ds = rng.permutation(np.unique(d_all))
    n = len(ds)
    n_te, n_va = max(1, int(round(frac[2] * n))), max(1, int(round(frac[1] * n)))
    te_d, va_d, tr_d = ds[:n_te], ds[n_te:n_te + n_va], ds[n_te + n_va:]
    idx = lambda s: np.flatnonzero(np.isin(d_all, s))
    return idx(tr_d), idx(va_d), idx(te_d), (tr_d, va_d, te_d)


def kfold_disease_splits(d_all, repeat: int = 0, k: int = 5, val_frac: float = 0.1):
    """Disease-level k-fold: in one repeat every treated disease is in the test set exactly once.
    Yields (fold, train_dis, val_dis, test_dis)."""
    rng = np.random.RandomState(1000 + repeat)
    ds = rng.permutation(np.unique(d_all))
    folds = np.array_split(ds, k)
    n_va = max(1, int(round(val_frac * len(ds))))
    for i in range(k):
        rest = rng.permutation(np.concatenate([folds[j] for j in range(k) if j != i]))
        yield i, rest[n_va:], rest[:n_va], folds[i]


def compound_clusters(g, c_all):
    """Near-duplicate groups for the compound-cold split: connected components of the compound-resembles-compound
    (CrC) graph restricted to compounds that have a treats edge. Returns (treated_compounds, cluster_of) where
    cluster_of[c] is a cluster id for treated compounds and -1 for every other compound."""
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components
    nC = g.n("Compound")
    treated = np.unique(c_all)
    A = g.matrix("CrC") if "CrC" in g.rel else sp.csr_matrix((nC, nC))
    A = ((A + A.T) > 0).tocsr()
    n, lab = connected_components(A[treated][:, treated], directed=False)
    cluster_of = np.full(nC, -1, dtype=int)
    cluster_of[treated] = lab
    return treated, cluster_of


def kfold_compound_splits(c_all, cluster_of, repeat: int = 0, k: int = 5, val_frac: float = 0.1):
    """Compound-level k-fold grouped by cluster (all compounds of a cluster go to the same side), balanced by the
    number of treats edges. In one repeat every treated compound is in the test set exactly once.
    Yields (fold, train_compounds, val_compounds, test_compounds)."""
    rng = np.random.RandomState(2000 + repeat)
    treated = np.unique(c_all)
    clusters = np.unique(cluster_of[treated])
    edges_of = {cl: int(np.sum(cluster_of[c_all] == cl)) for cl in clusters}
    members = {cl: treated[cluster_of[treated] == cl] for cl in clusters}
    order = sorted(clusters, key=lambda cl: (-edges_of[cl], rng.rand()))
    fold_of, load = {}, np.zeros(k)
    for cl in order:
        i = int(np.argmin(load + rng.rand(k) * 1e-6))
        fold_of[cl] = i
        load[i] += edges_of[cl]
    n_va = max(1, int(round(val_frac * len(treated))))
    for i in range(k):
        test = np.concatenate([members[cl] for cl in clusters if fold_of[cl] == i])
        rest = [cl for cl in clusters if fold_of[cl] != i]
        rng.shuffle(rest)
        val, train, n_val = [], [], 0
        for cl in rest:
            if n_val < n_va:
                val.append(members[cl]); n_val += len(members[cl])
            else:
                train.append(members[cl])
        yield i, np.concatenate(train), np.concatenate(val), test