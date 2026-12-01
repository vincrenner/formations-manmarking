"""Distance-based decomposition of the variation between phase shapes.

After McArdle & Anderson (2001).

With A = -1/2 D^2 and G the Gower-centred A, the share of the total variation tr(G)
explained by a design matrix X is tr(H G) / tr(G), H the hat matrix of X. Terms are
entered sequentially (type I), so a term's share is what it adds after the terms before
it.

Noise correction (adjusted-R2 style): a term with many levels (team-matches, line-up
segments) picks up phase noise by chance, each of its degrees of freedom about one
residual mean square. The corrected share subtracts that expectation, corrected_k = SS_k
- df_k * SS_res / (n - rank_full), with df_k the rank increment of the nested dummy
design.
"""

from multiprocessing import Pool

import numpy as np
import pandas as pd
import scipy.sparse as sp
from tqdm import tqdm

from formations.roles import emd

_S = None  # the shapes, shared with the worker processes (set before the pool forks)


def _rows(args):
    """Upper-triangle EMDs of rows i0..i1-1."""
    i0, i1 = args
    n = len(_S)
    return [(i, j, emd(_S[i], _S[j])) for i in range(i0, i1) for j in range(i + 1, n)]


def emd_matrix(S, path, workers=20):
    """[N, N] EMD between all shapes S [N, 10, 2], cached as float32 at `path`
    (.npy)."""
    if path.exists():
        D = np.load(path, mmap_mode="r")
        if len(D) == len(S):
            return D

    global _S
    _S = S
    n = len(S)
    D = np.zeros((n, n), dtype=np.float32)
    bounds = [
        (i, min(i + 20, n)) for i in range(0, n, 20)
    ]  # blocks of 20 rows per task
    with Pool(workers) as pool:
        for rows in tqdm(
            pool.imap_unordered(_rows, bounds),
            total=len(bounds),
            desc=f"EMD {path.stem}",
        ):
            for i, j, v in rows:
                D[i, j] = D[j, i] = v
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, D)
    return D


def sequential_shares(D, df, order):
    """Sequential shares of the total variation of the terms in `order` (columns of
    df), and of the residual."""
    # Gower centring: G = -1/2 J D^2 J
    A = -0.5 * np.asarray(D, dtype=np.float64) ** 2
    Am = A.mean(axis=1)
    G = A - Am[:, None] - Am[None, :] + float(Am.mean())
    del A
    total = float(np.trace(G))

    rows, prev, cols = [], 0.0, [np.ones((len(df), 1))]
    for t in order:
        # add the term's dummies to the design; tr(H G) = tr((X'X)^-1 X'GX)
        cols.append(pd.get_dummies(df[t], drop_first=True).to_numpy(dtype=float))
        X = np.hstack(cols)
        e = float(np.trace(np.linalg.lstsq(X.T @ X, X.T @ G @ X, rcond=None)[0]))
        rows.append(dict(term=t, share=(e - prev) / total))
        prev = e
    rows.append(dict(term="residual", share=1 - prev / total))
    return rows


def term_dfs(df, order):
    """{term: degrees of freedom}, the rank increments of the cumulative dummy design,
    and the full rank."""
    cols, prev, out = [sp.csr_matrix(np.ones((len(df), 1)))], 1, {}
    for t in order:  # rank(X) = rank(X'X), which is small
        dummies = pd.get_dummies(df[t], drop_first=True).to_numpy(dtype=np.float64)
        cols.append(sp.csr_matrix(dummies))
        X = sp.hstack(cols).tocsr()
        r = np.linalg.matrix_rank((X.T @ X).toarray(), hermitian=True)
        out[t] = r - prev
        prev = r
    return out, prev


def noise_corrected(shares, df, order):
    """Rows (term, df, raw and corrected shares of the total and of the stable part)
    from sequential_shares output."""
    s = {r["term"]: r["share"] for r in shares}
    dfs, rank = term_dfs(df, order)
    n = len(df)

    # each degree of freedom of a term absorbs about one residual mean square of noise
    ms_res = s["residual"] / (n - rank)
    corr = {t: s[t] - dfs[t] * ms_res for t in order}
    stable_raw, stable_corr = 1 - s["residual"], sum(corr.values())
    return [
        dict(
            term=t,
            df=dfs[t],
            n=n,
            share_total=s[t],
            share_total_corrected=corr[t],
            share_stable=s[t] / stable_raw,
            share_stable_corrected=corr[t] / stable_corr,
        )
        for t in order
    ]


# ------------------------------------------------------------- cell level, for resampling
# Every term is constant within a cell (a line-up segment and a label; labels change
# only at substitutions, so a cell is nearly always a whole segment). Every design is
# then X = Z W, Z the [N, C] cell indicator and W a cell-level design, and the Gower
# centring and all traces follow from C x C sums: resampling matches only re-indexes them.
# Team-match is nested in team and the segment in team-match, so each cumulative design
# is one grouping (closed form) plus at most the label's few dummies (Frisch-Waugh).
NESTED = ["TeamId", "team_match", "seg"]  # coarse to fine


def cell_sums(D, cell, n_cells, chunk=2000):
    """B [C, C]: sums of A = -1/2 D^2 over all pairs of phases of two cells (cell: cell
    index per phase)."""
    Z = sp.csr_matrix((np.ones(len(cell)), (np.arange(len(cell)), cell)),
                      shape=(len(cell), n_cells))
    B = np.zeros((n_cells, n_cells))
    for r0 in range(0, len(cell), chunk):
        A = -0.5 * np.asarray(D[r0 : r0 + chunk], dtype=np.float64) ** 2
        B += Z[r0 : r0 + chunk].T @ (Z.T @ A.T).T
    return B


def _explained(M, n, groups, label=None):
    """tr(H G) and rank of the design [grouping dummies, label dummies]: the grouping in
    closed form (group sums of M over group sizes), the label residualized on it."""
    g, ng = pd.factorize(groups)[0], None
    Zg = sp.csr_matrix((np.ones(len(g)), (np.arange(len(g)), g)))
    ng = np.asarray(Zg.T @ n).ravel()
    e = float((np.diag(Zg.T @ (Zg.T @ M).T) / ng).sum())
    rank = Zg.shape[1]
    if label is not None:
        L = pd.get_dummies(label, drop_first=True).to_numpy(dtype=float)
        L = L - Zg @ ((Zg.T @ (L * n[:, None])) / ng[:, None])  # minus weighted group means
        LtNL = (L.T * n) @ L
        r = np.linalg.matrix_rank(LtNL, hermitian=True)
        if r:
            e += float(np.trace(np.linalg.pinv(LtNL, hermitian=True) @ (L.T @ M @ L)))
            rank += r
    return e, rank


def cell_shares(B, n, cells, order):
    """sequential_shares + noise_corrected from cell sums B [C, C], sizes n [C] and the
    cells' terms (cells: one row per cell, columns `order`)."""
    N = n.sum()
    rows = B.sum(axis=1)
    m = B.sum() / N**2
    M = B - np.outer(rows, n) / N - np.outer(n, rows) / N + np.outer(n, n) * m  # Z'GZ
    total = -N * m  # tr(G)

    ss, dfs, prev_e, prev_r = {}, {}, 0.0, 1
    for k, t in enumerate(order):
        terms = order[: k + 1]
        nested = [u for u in NESTED if u in terms]
        if nested:
            e, r = _explained(M, n, cells[nested[-1]],
                              cells["label"] if "label" in terms else None)
        else:  # the label alone
            e, r = _explained(M, n, cells["label"])
        ss[t], dfs[t] = (e - prev_e) / total, r - prev_r
        prev_e, prev_r = e, r
    ms_res = (1 - prev_e / total) / (N - prev_r)
    corr = {t: ss[t] - dfs[t] * ms_res for t in order}
    stable_raw, stable_corr = prev_e / total, sum(corr.values())
    return [
        dict(term=t, df=dfs[t], n=int(N), share_total=ss[t], share_total_corrected=corr[t],
             share_stable=ss[t] / stable_raw, share_stable_corrected=corr[t] / stable_corr)
        for t in order
    ]
