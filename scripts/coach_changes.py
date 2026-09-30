"""Coach changes: does a club's mid-block shape, or its man-marking, change with the
coach?

    python -m scripts.coach_changes

Per team-match with at least 5 mid-block phases: the role-aligned mean of its
size-normalized mid-block phase shapes; per club, the EMD between its match means,
matches in date order.
1. Blind search: for every club, the single cut of its match sequence into before /
   after (at least 5 matches each) with the highest PERMANOVA R2 (1 - within / total sum
   of squared EMDs); p = share of random match orders whose best cut reaches this R2
   (200 permutations).
2. Every coach change of the season (data/coach_changes.csv, public sources): R2 of the
   cut at the change (at least 3 matches on each side), its rank among all cuts, p =
   share of random match orders in which the same cut reaches this R2 (500
   permutations); man share (man-marking + pressing, mid-block) before and after, with a
   bootstrap 95% interval of the difference over team-matches.
Writes results/tables/coach_blind_search.csv and coach_changes.csv.
"""

import json

import numpy as np
import pandas as pd

from config import CLUBS_FILE, COACH_CHANGES_FILE, TABLES_PATH
from formations.phases import labelled_shapes, match_dates
from formations.roles import emd, mean_shape
from scripts.marking import MID

MIN_PHASES = 5  # a team-match needs this many mid-block phases for a mean shape


def team_match_means():
    """Mid-block phases of the team-matches with at least MIN_PHASES of them, their
    shapes X, and {MatchId_TeamId: role-aligned mean shape}."""
    phases, X = labelled_shapes(("mid-block",))
    phases["key"] = phases.MatchId + "_" + phases.TeamId
    n = phases.key.value_counts()
    keep = phases.key.isin(n[n >= MIN_PHASES].index).to_numpy()
    phases, X = phases[keep].reset_index(drop=True), X[keep]

    rows_of = pd.Series(np.arange(len(phases)), index=phases.key).groupby(level=0)
    means = {k: mean_shape(list(X[i.to_numpy()]))[0] for k, i in rows_of}
    return phases, X, means


def club_matrix(team_id, phases, means, dates):
    """The club's team-match keys in date order, and the [n, n] EMD between their mean
    shapes."""
    date_of = lambda key: dates[key.split("_")[0]]
    keys = sorted(phases.key[phases.TeamId == team_id].unique(), key=date_of)
    D = np.array(
        [[emd(means[a], means[b]) if a != b else 0.0 for b in keys] for a in keys]
    )
    return keys, D


def split_r2(D2, s):
    """PERMANOVA R2 of the split [0, s) | [s, n) for a squared-distance matrix: the
    share of the total sum of squares that lies between the two periods."""
    n = len(D2)
    within = D2[:s, :s].sum() / (2 * s) + D2[s:, s:].sum() / (2 * (n - s))
    total = D2.sum() / (2 * n)
    return 1 - within / total


def blind_search(D2, names, dates):
    """For every club, the best single cut of its season and its permutation p-value."""
    rows = []
    for team, (keys, D) in D2.items():
        n = len(keys)
        cuts = range(5, n - 5)  # at least 5 matches on each side
        r2 = [split_r2(D, s) for s in cuts]
        best = int(np.argmax(r2))
        s = cuts[best]

        # null: the best cut of the same matches in random order
        rng = np.random.default_rng(0)
        null = []
        for _ in range(200):
            p = rng.permutation(n)
            Dp = D[np.ix_(p, p)]
            null.append(max(split_r2(Dp, t) for t in cuts))

        rows.append(
            dict(
                club=names[team],
                matches=n,
                split_after=dates[keys[s - 1].split("_")[0]].date(),
                before=s,
                R2=round(r2[best], 3),
                p=round(float(np.mean(np.array(null) >= r2[best])), 3),
            )
        )
    return pd.DataFrame(rows).sort_values("R2", ascending=False)


def test_changes(changes, D2, ids, dates, man_tm):
    """For every coach change: the shape split at the change, and the man share
    before and after it."""
    rows = []
    rng = np.random.default_rng(0)
    for r in changes.itertuples():
        keys, D = D2[ids[r.club]]
        n = len(keys)
        s = sum(
            dates[k.split("_")[0]] < r.date for k in keys
        )  # matches before the change
        row = dict(
            club=r.club,
            change=f"{r.outgoing} -> {r.incoming}",
            date=r.date.date(),
            before=s,
        )
        if s < 3 or n - s < 3:  # too early or too late in the season to test
            rows.append(row)
            continue

        # shape: R2 of the cut at the change, its rank among all cuts, and the share of
        # random match orders in which the same cut does as well
        r2 = split_r2(D, s)
        allr2 = [split_r2(D, t) for t in range(3, n - 2)]
        rank = 1 + sum(v > r2 for v in allr2)
        null = [
            split_r2(D[np.ix_(p, p)], s)
            for p in (rng.permutation(n) for _ in range(500))
        ]

        # man share per team-match, before vs after, with a bootstrap over team-matches
        m = np.array([man_tm.get(k, np.nan) for k in keys])
        before, after = np.nanmean(m[:s]), np.nanmean(m[s:])
        boot = [
            np.nanmean(rng.choice(m[s:], n - s)) - np.nanmean(rng.choice(m[:s], s))
            for _ in range(1000)
        ]
        lo, hi = np.percentile(boot, 2.5), np.percentile(boot, 97.5)

        rows.append(
            dict(
                row,
                R2_at_change=round(r2, 3),
                rank_among_cuts=f"{rank}/{len(allr2)}",
                p_shuffled=round(float(np.mean(np.array(null) >= r2)), 3),
                man_before=round(before, 3),
                man_after=round(after, 3),
                diff_CI=f"[{lo:+.3f}, {hi:+.3f}]",
            )
        )
    return pd.DataFrame(rows)


def main():
    pd.set_option("display.width", 250)
    names = {c["dfl_id"]: c["name"] for c in json.load(open(CLUBS_FILE))}
    ids = {v: k for k, v in names.items()}
    dates = match_dates()

    # squared EMD between each club's match means, matches in date order
    phases, _, means = team_match_means()
    D2 = {}
    for team in sorted(phases.TeamId.unique()):
        keys, D = club_matrix(team, phases, means, dates)
        D2[team] = (keys, D**2)

    blind = blind_search(D2, names, dates)
    print("blind search, best single cut per club:\n", blind.to_string(index=False))

    # man share (man-marking + pressing) per team-match, phases weighted by length
    ph = pd.read_parquet(MID / "phases.parquet")
    ph["key"] = ph.MatchId + "_" + ph.TeamId
    man_tm = ph.groupby("key").apply(
        lambda g: np.average(g.man + g.press, weights=g["T"])
    )

    changes = pd.read_csv(COACH_CHANGES_FILE, parse_dates=["date"])
    t = test_changes(changes, D2, ids, dates, man_tm)
    print("\ncoach changes:\n", t.to_string(index=False))
    tested = t.p_shuffled.notna()
    n_split = (t.p_shuffled[tested] < 0.02).sum()
    print(f"{n_split} of {tested.sum()} testable changes split the shapes at p < 0.02")

    TABLES_PATH.mkdir(parents=True, exist_ok=True)
    blind.to_csv(TABLES_PATH / "coach_blind_search.csv", index=False)
    t.to_csv(TABLES_PATH / "coach_changes.csv", index=False)


if __name__ == "__main__":
    main()
