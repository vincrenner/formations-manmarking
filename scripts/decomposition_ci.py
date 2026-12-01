"""Bootstrap intervals for the mid-block decomposition (scripts.decomposition), as a
commonality partition of the stable variation.

    python -m scripts.decomposition_ci [--reps 1000] [--workers 20]

The two orders of scripts.decomposition give the same total for label and team, so the
stable variation splits without an order: label only (its share after the team), team
only (after the label), shared by both (the rest of the label's share when it enters
first), match and line-up segment. All shares are noise-corrected and of the stable
variation, as are `label` and `team` (each with the shared part); `stable` is the stable
part of all variation.

Intervals by half-sampling matches: each replicate keeps a random half of the matches
(both teams of a match together), without replacement. For half-samples the spread of
the estimates around the full-sample one is about its standard error (sigma^2/m * (1 -
m/n) = sigma^2/n at m = n/2), so the interval is the estimate +- 1.96 SD of the
replicates. Not the bootstrap with replacement: a match drawn twice puts identical phases
in two team-matches of one team, which inflates the team's share and deflates the
match's (the full-sample estimate fell outside its own percentile interval). Each
replicate re-indexes cell sums of the cached EMD matrix (formations.decomposition), so
no EMD is recomputed. Writes results/tables/decomposition_ci.csv.
"""

import argparse
from multiprocessing import Pool

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from tqdm import tqdm

from config import TABLES_PATH, WORKERS
from formations.decomposition import cell_shares, cell_sums
from formations.phases import labelled_shapes
from scripts.decomposition import ORDERS, emd_path

PARTS = ["label_only", "shared", "team_only", "team_match", "seg"]
TOTALS = ["label", "team", "stable"]  # label and team each with the shared part
_B = _N = _CELLS = None  # shared with the workers (set before the pool forks)


def partition(B, n, cells):
    """{part: share of the stable variation, stable: stable share of all variation}."""
    s = {m: {r["term"]: r for r in cell_shares(B, n, cells, o)} for m, o in ORDERS.items()}
    lf, tf = s["label first"], s["team first"]
    out = dict(
        label_only=tf["label"]["share_stable_corrected"],
        shared=lf["label"]["share_stable_corrected"] - tf["label"]["share_stable_corrected"],
        team_only=lf["TeamId"]["share_stable_corrected"],
        team_match=lf["team_match"]["share_stable_corrected"],
        seg=lf["seg"]["share_stable_corrected"],
    )
    out["label"] = out["label_only"] + out["shared"]
    out["team"] = out["team_only"] + out["shared"]
    out["stable"] = sum(r["share_total_corrected"] for r in lf.values())
    return out


def _init():
    threadpool_limits(1)  # one BLAS thread per worker; the pool is the parallelism


def replicate(seed):
    """One replicate: a random half of the matches, without replacement."""
    rng = np.random.default_rng(seed)
    matches = _CELLS.MatchId.unique()
    keep = _CELLS.MatchId.isin(rng.choice(matches, len(matches) // 2, replace=False))
    idx = np.flatnonzero(keep.to_numpy())
    return partition(_B[np.ix_(idx, idx)], _N[idx], _CELLS.iloc[idx].reset_index(drop=True))


def main():
    global _B, _N, _CELLS
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=WORKERS)
    a = ap.parse_args()

    phases, _ = labelled_shapes(("mid-block",))
    d = phases.reset_index(drop=True)
    d["label"] = d.y.astype(str)
    d["team_match"] = d.MatchId + "_" + d.TeamId
    cell, uniq = pd.factorize(d.seg + "|" + d.label)
    D = np.load(emd_path("mid-block"), mmap_mode="r")  # written by scripts.decomposition
    _B = cell_sums(D, cell, len(uniq))
    _N = np.bincount(cell).astype(float)
    _CELLS = d.groupby(cell)[["label", "TeamId", "team_match", "seg", "MatchId"]].first()
    _CELLS = _CELLS.reset_index(drop=True)

    est = partition(_B, _N, _CELLS)
    with Pool(a.workers, initializer=_init) as pool:
        reps = pd.DataFrame(tqdm(pool.imap(replicate, range(a.reps)), total=a.reps))

    # half_mean: the replicates' mean, a check that halving the data biases no share
    rows = [dict(part=p, estimate=est[p], se=reps[p].std(), half_mean=reps[p].mean())
            for p in PARTS + TOTALS]
    t = pd.DataFrame(rows)
    t["lo"], t["hi"] = t.estimate - 1.96 * t.se, t.estimate + 1.96 * t.se
    print(f"mid-block, {len(d)} phases, {d.MatchId.nunique()} matches, {a.reps} half-samples")
    print((100 * t.set_index("part")).round(1).to_string())
    TABLES_PATH.mkdir(parents=True, exist_ok=True)
    t.to_csv(TABLES_PATH / "decomposition_ci.csv", index=False)


if __name__ == "__main__":
    main()
