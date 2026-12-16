"""Degree-weighted metapath features for Compound -> Disease pairs (a simplified DWPC).

Each metapath is a list of (metaedge, reversed?) steps. Path weights are damped by node degree
(exponent w, 0.4 as in the Hetionet paper). This counts walks, not strictly simple paths: a
documented simplification.

LEAKAGE CONTROL: `keep_ctd` is a boolean mask over the Compound-treats-Disease edges that the
features are allowed to see. Held-out (validation/test) treats edges are masked out before ANY
path is computed, including paths that pass through CtD (CrCtD, CtDrD, CcSEcCtD).
The Compound-palliates-Disease (CpD) relation is never used as a feature.
"""
from __future__ import annotations

import warnings

import numpy as np
import scipy.sparse as sp

from .graph import HetGraph

F, R = False, True
METAPATHS = {
    "CbGaD":      [("CbG", F), ("DaG", R)],
    "CuGdD":      [("CuG", F), ("DdG", R)],
    "CdGuD":      [("CdG", F), ("DuG", R)],
    "CuGuD":      [("CuG", F), ("DuG", R)],
    "CdGdD":      [("CdG", F), ("DdG", R)],
    "CbGiGaD":    [("CbG", F), ("GiG", F), ("DaG", R)],
    "CbGpPWpGaD": [("CbG", F), ("GpPW", F), ("GpPW", R), ("DaG", R)],
    "CrCtD":      [("CrC", F), ("CtD", F)],
    "CtDrD":      [("CtD", F), ("DrD", F)],
    "CcSEcCtD":   [("CcSE", F), ("CcSE", R), ("CtD", F)],
}

# Optional disease-similarity transfer paths (used only with extra=True; the default 10 are unchanged).
# C-treats-D'-(shares anatomy / symptom)-D. The D' == D term is always removed (no self-walk).
EXTRA_SIM = {"CtDlAlD": "DlA", "CtDpSpD": "DpS"}


def _damp(A: sp.csr_matrix, w: float) -> sp.csr_matrix:
    r = np.asarray(A.sum(1)).ravel()
    c = np.asarray(A.sum(0)).ravel()
    rinv = np.where(r > 0, np.power(np.maximum(r, 1), -w), 0.0)
    cinv = np.where(c > 0, np.power(np.maximum(c, 1), -w), 0.0)
    return sp.diags(rinv) @ A @ sp.diags(cinv)


def metapath_features(g: HetGraph, keep_ctd: np.ndarray, w: float = 0.4, drop_self_walk: bool = False,
                      extra: bool = False, degree: bool = False):
    """Return (features[nCompound, nDisease, K], names).

    degree=True appends two per-compound degree features (constant across diseases): degCtD = log1p(number of
    treats edges of the compound among the KEPT edges only) and degCG = log1p(number of gene links CbG+CuG+CdG).
    drop_self_walk=True removes the C'=C term of CcSEcCtD (compound -> side effect -> the SAME
    compound -> disease). Without it, a training pair's own treats edge adds a walk to its own
    feature, which is absent for held-out pairs. Default False keeps the original behaviour.
    """
    cache: dict[str, sp.csr_matrix] = {}
    mats, names = [], []
    paths = dict(METAPATHS)
    if extra:
        paths.update({k: None for k in EXTRA_SIM})
    for name, steps in paths.items():
        if name in EXTRA_SIM:
            rel = EXTRA_SIM[name]
            if rel not in g.rel or "CtD" not in g.rel:
                warnings.warn(f"metapath {name} skipped, missing relation {rel}")
                continue
            if "CtD" not in cache:
                cache["CtD"] = g.matrix("CtD", keep_ctd)
            B = _damp(g.matrix(rel), w)
            S = (B @ B.T).tocsr()
            S = (S - sp.diags(S.diagonal())).tocsr()      # remove D' == D
            S.eliminate_zeros()
            M = (_damp(cache["CtD"], w) @ S).toarray()
            pos = M[M > 0]
            mats.append(np.log1p(M / (pos.mean() if pos.size else 1.0)))
            names.append(name)
            continue
        missing = [me for me, _ in steps if me not in g.rel]
        if missing:
            warnings.warn(f"metapath {name} skipped, missing relation(s): {missing}")
            continue
        M = None
        for step_i, (me, rev) in enumerate(steps):
            if me not in cache:
                cache[me] = g.matrix(me, keep_ctd if me == "CtD" else None)
            A = cache[me].T.tocsr() if rev else cache[me]
            A = _damp(A, w)
            M = A if M is None else M @ A
            if drop_self_walk and name == "CcSEcCtD" and step_i == 1:
                M = (M - sp.diags(M.diagonal())).tocsr()   # compound x compound: drop C' == C
                M.eliminate_zeros()
        M = M.toarray()
        pos = M[M > 0]
        scale = pos.mean() if pos.size else 1.0
        mats.append(np.log1p(M / scale))
        names.append(name)
    if degree:
        nC, nD = g.n("Compound"), g.n("Disease")
        r = g.rel["CtD"]
        deg_ctd = np.bincount(r.src[keep_ctd], minlength=nC).astype(float)
        deg_cg = np.zeros(nC)
        for me in ("CbG", "CuG", "CdG"):
            if me in g.rel:
                deg_cg += np.bincount(g.rel[me].src, minlength=nC)
        for nm, v in (("degCtD", deg_ctd), ("degCG", deg_cg)):
            mats.append(np.repeat(np.log1p(v)[:, None], nD, axis=1))
            names.append(nm)
    return np.stack(mats, axis=-1), names