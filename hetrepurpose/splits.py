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