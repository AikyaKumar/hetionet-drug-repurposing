"""Degree-preserving permutation of the Compound-treats-Disease edges (bipartite edge swaps)."""
import copy

import numpy as np

from .graph import Relation


def permute_treats(g, seed: int, swaps_per_edge: int = 100):
    """Return a copy of g whose CtD edges are randomly rewired with every compound's and every disease's
    number of treats edges unchanged. Swap (c1,d1),(c2,d2) -> (c1,d2),(c2,d1); rejected if it would create
    a duplicate edge. All other relations (including palliates) are untouched."""
    r = g.rel["CtD"]
    c, d = r.src.copy(), r.dst.copy()
    nD = g.n(r.dst_kind)
    present = set((c.astype(np.int64) * nD + d).tolist())
    rng = np.random.RandomState(seed)
    E = len(c)
    for i, j in rng.randint(0, E, size=(swaps_per_edge * E, 2)):
        ci, cj, di, dj = int(c[i]), int(c[j]), int(d[i]), int(d[j])
        if ci == cj or di == dj:
            continue
        a, b = ci * nD + dj, cj * nD + di
        if a in present or b in present:
            continue
        present -= {ci * nD + di, cj * nD + dj}
        present |= {a, b}
        d[i], d[j] = dj, di
    g2 = copy.copy(g)
    g2.rel = dict(g.rel)
    g2.rel["CtD"] = Relation(r.src_kind, r.dst_kind, c, d)
    return g2