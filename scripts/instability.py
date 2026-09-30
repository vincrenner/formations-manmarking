"""Man-marking and the mid-block: does more man-marking move a team away from its
label, or make its block unstable?

    python -m scripts.instability [--min-phases 4]

Per team-match with at least `min_phases` mid-block phases: the spread = mean EMD
between its phases (size-normalized shapes, EMD matrix of scripts.decomposition), the
man share = phase-length weighted mean of man-marking + pressing of the marking HMM
(scripts.marking), and the mean distance of its phases to their own label template
(d_label, scripts.templates). Spearman over team-matches, with the team removed (ranks
demeaned within team), and over clubs. Writes results/tables/instability.csv
(team-matches), instability_summary.csv (the correlations) and clubs.csv (per club: man
share, d_label, agreement).
"""

import argparse
import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from config import CACHE_PATH, CLUBS_FILE, TABLES_PATH
from formations.phases import labelled_shapes
from scripts.decomposition import emd_path
from scripts.marking import MID


def within_team(a, b, team):
    """Spearman of a and b after removing each team's mean rank."""
    ra, rb = pd.Series(a).rank(), pd.Series(b).rank()
    g = pd.Series(np.asarray(team))
    ra = ra - ra.groupby(g).transform("mean")
    rb = rb - rb.groupby(g).transform("mean")
    return float(np.corrcoef(ra, rb)[0, 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-phases", type=int, default=4)
    a = ap.parse_args()
    names = {c["dfl_id"]: c["name"] for c in json.load(open(CLUBS_FILE))}

    # mid-block phases, in the order of the cached EMD matrix
    phases, _ = labelled_shapes(("mid-block",))
    D = np.load(emd_path("mid-block"), mmap_mode="r")
    assert len(D) == len(phases), (len(D), len(phases))

    # man share (man-marking + pressing) and distance to the own label template
    h = pd.read_parquet(MID / "phases.parquet").set_index("sample_id")
    phases["man"] = phases.sample_id.map(h.man + h.press)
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


if __name__ == "__main__":
    main()
