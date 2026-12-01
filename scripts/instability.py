"""Man-marking and the mid-block: does more man-marking move a team away from its
label, or make its block unstable?

    python -m scripts.instability [--min-phases 4]

Per team-match with at least `min_phases` mid-block phases: the spread = mean EMD
between its phases (size-normalized shapes, EMD matrix of scripts.decomposition), the
man share = phase-length weighted mean of man-marking of the marking HMM
(scripts.marking), and the mean distance of its phases to their own label template
(d_label, scripts.templates). Spearman over team-matches, with the team removed (ranks
demeaned within team), and over clubs. Writes results/tables/instability.csv
(team-matches), instability_summary.csv (the correlations) and clubs.csv (per club: man
share, d_label, agreement).

d_label mixes where a team-match's average shape sits with how far its phases scatter
around it. Mean vs spread separates the two: per team-match and label (>= `min_phases`
phases), the phases on the slots of the label template T (role-aligned mean of up to
1500 phases of the label), and

    mean |x - T|^2 = |xbar - T|^2 + mean |x - xbar|^2      (per player, exact)

offset + spread. A mean of n scattered phases misses T by chance, so the corrected offset
subtracts its expected error s^2 / n (s^2: unbiased within variance); `offset_team` uses
the team's own mean of the label from its other matches (>= 20 phases) instead of T.
Direction: the share of the match means' variation around T (within label) that is
linear in the man share, against man shares permuted within label. Writes
instability_offset.csv (correlations) and instability_direction.csv.
"""

import argparse
import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from config import CACHE_PATH, CLUBS_FILE, TABLES_PATH
from formations.phases import labelled_shapes
from formations.roles import align, mean_shape
from scripts.decomposition import emd_path
from scripts.marking import MID

TEMPLATE_PHASES = 1500
PERMUTATIONS = 1000


def within_team(a, b, team):
    """Spearman of a and b after removing each team's mean rank."""
    ra, rb = pd.Series(a).rank(), pd.Series(b).rank()
    g = pd.Series(np.asarray(team))
    ra = ra - ra.groupby(g).transform("mean")
    rb = rb - rb.groupby(g).transform("mean")
    return float(np.corrcoef(ra, rb)[0, 1])


def sq(d):
    """Mean squared distance per player of the difference(s) d [..., 10, 2]."""
    return (d**2).sum(-1).mean(-1)


def mean_vs_spread(phases, X, min_phases, seed=0):
    """Per team-match and label: man share, spread, offset and corrected offsets (see the
    module docstring), and the match means' deviations from T [cells, 20]."""
    rng = np.random.default_rng(seed)
    T = {}
    for c in sorted(phases.y.unique()):
        ii = np.flatnonzero(phases.y == c)
        ii = rng.choice(ii, min(TEMPLATE_PHASES, len(ii)), replace=False)
        T[c] = mean_shape(list(X[ii]))[0]
    A = np.stack([align(T[c], x) for c, x in zip(phases.y, X)])

    rows, dev = [], []
    for (match, team, c), g in phases.groupby(["MatchId", "TeamId", "y"]):
        ok = g[g.man.notna()]
        if len(g) < min_phases or ok.empty:
            continue
        a = A[g.index]
        n, xbar = len(a), a.mean(0)
        spread = float(sq(a - xbar).mean())
        chance = spread / (n - 1)  # s^2 / n
        other = phases.index[
            (phases.TeamId == team) & (phases.y == c) & (phases.MatchId != match)
        ]
        own = A[other].mean(0) if len(other) >= 20 else None
        rows.append(
            dict(
                MatchId=match,
                TeamId=team,
                y=c,
                n=n,
                man=float(np.average(ok.man, weights=ok.seconds)),
                total=float(sq(a - T[c]).mean()),
                spread=spread,
                offset=float(sq(xbar - T[c])),
                offset_corrected=float(sq(xbar - T[c])) - chance,
                offset_team_corrected=float(sq(xbar - own)) - chance
                if own is not None
                else np.nan,
            )
        )
        dev.append((xbar - T[c]).ravel())
    return pd.DataFrame(rows), np.stack(dev)


def linear_share(dev, z, y):
    """Share of the variation of dev [cells, k] around its label means that is linear
    in z, within label."""
    num = den = 0.0
    for c in np.unique(y):
        m = y == c
        d, zc = dev[m] - dev[m].mean(0), z[m] - z[m].mean()
        num += (np.outer(zc, zc @ d / (zc @ zc)) ** 2).sum()
        den += (d**2).sum()
    return num / den


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-phases", type=int, default=4)
    a = ap.parse_args()
    names = {c["dfl_id"]: c["name"] for c in json.load(open(CLUBS_FILE))}

    # mid-block phases, in the order of the cached EMD matrix
    phases, X = labelled_shapes(("mid-block",))
    D = np.load(emd_path("mid-block"), mmap_mode="r")
    assert len(D) == len(phases), (len(D), len(phases))

    # man share (man-marking) and distance to the own label template
    h = pd.read_parquet(MID / "phases.parquet").set_index("sample_id")
    phases["man"] = phases.sample_id.map(h.man)
    lvl = pd.read_parquet(CACHE_PATH / "templates.parquet").set_index("sample_id")
    phases["d_label"] = phases.sample_id.map(lvl.d_label)
    phases["agree"] = phases.sample_id.map(lvl.agree).astype(float)

    # per team-match: how much do its phases differ from each other?
    rows = []
    for (match, team), g in phases.groupby(["MatchId", "TeamId"]):
        ok = g[g.man.notna()]  # phases the HMM could score (>= 4 s of clean frames)
        if len(g) < a.min_phases or ok.empty:
            continue
        i = g.index.to_numpy()
        sub = np.asarray(D[np.ix_(i, i)], dtype=np.float64)
        rows.append(
            dict(
                MatchId=match,
                TeamId=team,
                n=len(g),
                spread=float(sub[np.triu_indices(len(i), 1)].mean()),
                man=float(np.average(ok.man, weights=ok.seconds)),
                d_label=float(np.average(g.d_label, weights=g.seconds)),
            )
        )
    t = pd.DataFrame(rows)
    t["club"] = t.TeamId.map(names)
    clubs = t.groupby("club")[["man", "spread", "d_label"]].mean()
    print(f"{len(t)} team-matches with >= {a.min_phases} mid-block phases")

    # rank correlations over team-matches, within clubs, and over clubs
    summary = pd.DataFrame(
        [
            dict(
                outcome=y,
                team_matches=spearmanr(t.man, t[y])[0],
                team_removed=within_team(t.man, t[y], t.TeamId),
                clubs=spearmanr(clubs.man, clubs[y])[0],
            )
            for y in ("spread", "d_label")
        ]
    ).set_index("outcome")
    print("Spearman with the man share:\n", summary.round(2).to_string())
    q = pd.qcut(t.man, 4, labels=["Q1 least man", "Q2", "Q3", "Q4 most man"])
    by_quartile = t.groupby(q, observed=True)[["man", "spread", "d_label"]].mean()
    print(by_quartile.round(3).to_string())

    TABLES_PATH.mkdir(parents=True, exist_ok=True)
    t.to_csv(TABLES_PATH / "instability.csv", index=False)
    summary.to_csv(TABLES_PATH / "instability_summary.csv")

    # per club over its mid-block phases, phase-length weighted
    def wmean(g, col):  # ignoring phases without a value
        v = g[col].to_numpy(float)
        ok = ~np.isnan(v)
        if not ok.any():
            return np.nan
        return float(np.average(v[ok], weights=g.seconds.to_numpy()[ok]))

    def club_row(g):
        return pd.Series(
            dict(
                phases=len(g),
                minutes=g.seconds.sum() / 60,
                man=wmean(g, "man"),
                d_label=wmean(g, "d_label"),
                agree=wmean(g, "agree"),
            )
        )

    per_club = phases.groupby("TeamId").apply(club_row)
    per_club.insert(0, "club", per_club.index.map(names))
    per_club = per_club.sort_values("man", ascending=False)
    print("\nclubs (mid-block):\n", per_club.round(3).to_string())
    rho_d = spearmanr(per_club.man, per_club.d_label)[0]
    rho_agree = spearmanr(per_club.man, per_club.agree)[0]
    print(
        f"Spearman over clubs, man share vs d_label {rho_d:+.2f}, vs agreement", end=" "
    )
    print(f"{rho_agree:+.2f}")
    per_club.to_csv(TABLES_PATH / "clubs.csv")

    # mean vs spread: does man-marking move the average block, or only scatter it?
    cells, dev = mean_vs_spread(phases, X, a.min_phases)
    by_team = cells.groupby("TeamId")
    cols = ["total", "spread", "offset", "offset_corrected", "offset_team_corrected"]
    offset = []
    for y in cols:
        s = cells.dropna(subset=[y]).reset_index(drop=True)
        cm = by_team[["man", y]].mean().dropna()
        offset.append(
            dict(
                outcome=y,
                share_of_total=float((s[y] / s.total).mean()),
                team_matches=spearmanr(s.man, s[y])[0],
                team_removed=within_team(s.man, s[y], s.TeamId),
                clubs=spearmanr(cm.man, cm[y])[0],
            )
        )
    offset = pd.DataFrame(offset).set_index("outcome")
    print(f"\nmean vs spread, {len(cells)} team-match x label cells:")
    print(offset.round(2).to_string())
    q = pd.qcut(cells.man, 4, labels=["Q1 least man", "Q2", "Q3", "Q4 most man"])
    print(cells.groupby(q, observed=True)[["man"] + cols].mean().round(3).to_string())
    offset.to_csv(TABLES_PATH / "instability_offset.csv")

    # direction: do man-oriented matches shift their average shape the same way?
    y, z = cells.y.to_numpy(), cells.man.to_numpy()
    rng = np.random.default_rng(0)
    null = []
    for _ in range(PERMUTATIONS):
        p = z.copy()
        for c in np.unique(y):
            m = np.flatnonzero(y == c)
            p[m] = rng.permutation(p[m])
        null.append(linear_share(dev, p, y))
    null = np.array(null)
    direction = pd.DataFrame(
        [
            dict(
                predictor="man share",
                share=linear_share(dev, z, y),
                chance=null.mean(),
                chance_95=np.percentile(null, 95),
                p=(null >= linear_share(dev, z, y)).mean(),
            )
        ]
    )
    # the team, for scale: share of the same variation between teams, within label
    num = den = 0.0
    for c in np.unique(y):
        m = y == c
        d = dev[m] - dev[m].mean(0)
        fit = pd.DataFrame(d).groupby(cells.TeamId[m].to_numpy()).transform("mean")
        num += (fit.to_numpy() ** 2).sum()
        den += (d**2).sum()
    direction.loc[1] = dict(predictor="team", share=num / den)
    print("\nshare of the match means' variation (within label):")
    print(direction.round(3).to_string(index=False))
    direction.to_csv(TABLES_PATH / "instability_direction.csv", index=False)


if __name__ == "__main__":
    main()
