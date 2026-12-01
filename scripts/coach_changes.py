"""Coach changes: does a club's mid-block shape, or its man-marking, change with the
coach?

    python -m scripts.coach_changes

Per team-match with at least 5 mid-block phases: the role-aligned mean of its
size-normalized mid-block phase shapes, and its man share (phases weighted by length).

Every coach change of the season (data/coach_changes.csv, public sources) compares the
outgoing coach's tenure with the incoming coach's, and nothing else: matches under an
interim coach and under earlier or later coaches are left out; a change is tested with
at least 3 matches on each side. Shape and man share get the same measure, the
PERMANOVA R2 (the share of the variation between the matches that lies between the two
tenures) from the squared distances between the matches: squared EMD between mean
shapes, or the squared difference of man shares.
Reference (placebo): every split with at least 3 matches on each side inside a single
coach's tenure, pooled over all clubs; the share of them that reach the change's R2. It
asks whether a coaching change is larger than an ordinary break within a season.
Writes results/tables/coach_changes.csv and coach_changes_overall.csv.
"""

import json

import numpy as np
import pandas as pd

from config import CLUBS_FILE, COACH_CHANGES_FILE, TABLES_PATH
from formations.phases import labelled_shapes, match_dates
from formations.roles import emd, mean_shape
from scripts.marking import MID

MIN_PHASES = 5  # a team-match needs this many mid-block phases for a mean shape
MIN_SIDE = 3  # matches on each side of a split
MEASURES = ("shape", "man")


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


def man_per_match():
    """Man share per team-match, phases weighted by length."""
    ph = pd.read_parquet(MID / "phases.parquet")
    ph["key"] = ph.MatchId + "_" + ph.TeamId
    return ph.groupby("key")[["man", "T"]].apply(
        lambda g: np.average(g.man, weights=g["T"])
    )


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


def tenures(keys, dates, changes):
    """Coach index per match (0, 1, ... in order of the club's changes), -1 under an
    interim coach. A match on the day of a dismissal was the old coach's last."""
    d = pd.DatetimeIndex([dates[k.split("_")[0]] for k in keys])
    coach = np.zeros(len(keys), int)
    for i, ch in enumerate(changes.sort_values("date").itertuples()):
        first = ch.first_match if pd.notna(ch.first_match) else ch.date
        coach[np.asarray(d.normalize() > ch.date)] = -1
        coach[np.asarray(d >= first)] = i + 1
    return coach


def club_data(team, phases, means, dates, man, changes):
    """The club's matches in date order: coach index, man share, and per measure the
    squared distances between the matches."""
    keys, D = club_matrix(team, phases, means, dates)
    m = man.reindex(keys).to_numpy()
    return dict(
        coach=tenures(keys, dates, changes),
        man_share=m,
        shape=D**2,
        man=(m[:, None] - m[None, :]) ** 2,
    )


def placebo(clubs):
    """R2 of every split inside a single coach's tenure, pooled over all clubs, per
    measure."""
    out = {x: [] for x in MEASURES}
    for c in clubs.values():
        for t in set(c["coach"]) - {-1}:
            idx = np.flatnonzero(c["coach"] == t)
            for x in MEASURES:
                D2 = c[x][np.ix_(idx, idx)]
                out[x] += [split_r2(D2, s) for s in range(MIN_SIDE, len(idx) - MIN_SIDE + 1)]
    return {x: np.array(r) for x, r in out.items()}


def test_changes(changes, clubs, ids, null):
    """For every coach change: R2 of shape and man share between the outgoing and the
    incoming coach's tenures, against the placebo, and the man share under each."""
    rows = []
    for r in changes.itertuples():
        c = clubs[ids[r.club]]
        same = changes[changes.club == r.club].sort_values("date").reset_index()
        i = int(same.index[same.date == r.date][0])  # change i: coach i -> coach i + 1
        idx = np.flatnonzero((c["coach"] == i) | (c["coach"] == i + 1))
        s = int((c["coach"][idx] == i).sum())
        n = len(idx)
        first = r.first_match if pd.notna(r.first_match) else r.date
        row = dict(
            club=r.club,
            change=f"{r.outgoing} -> {r.incoming}",
            date=r.date.date(),
            first_match=first.date(),
            before=s,
            after=n - s,
        )
        if s < MIN_SIDE or n - s < MIN_SIDE:  # too early or too late to test
            rows.append(row)
            continue

        for x in MEASURES:
            r2 = split_r2(c[x][np.ix_(idx, idx)], s)
            row[f"R2_{x}"] = round(r2, 3)
            row[f"placebo_{x}"] = round(float(np.mean(null[x] >= r2)), 3)
        m = c["man_share"][idx]
        row["man_before"], row["man_after"] = round(m[:s].mean(), 3), round(m[s:].mean(), 3)
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    pd.set_option("display.width", 250)
    names = {c["dfl_id"]: c["name"] for c in json.load(open(CLUBS_FILE))}
    ids = {v: k for k, v in names.items()}
    dates = match_dates()
    changes = pd.read_csv(COACH_CHANGES_FILE, parse_dates=["date", "first_match"])

    phases, _, means = team_match_means()
    man = man_per_match()
    clubs = {
        team: club_data(
            team, phases, means, dates, man, changes[changes.club == names[team]]
        )
        for team in sorted(phases.TeamId.unique())
    }

    null = placebo(clubs)
    overall = {}
    for x in MEASURES:
        overall.update(
            {
                f"placebo_splits_{x}": len(null[x]),
                f"placebo_R2_median_{x}": np.median(null[x]),
                f"placebo_R2_95_{x}": np.percentile(null[x], 95),
            }
        )
    overall = pd.Series(overall).round(3)
    print("placebo splits inside single tenures:\n", overall.to_string())

    t = test_changes(changes, clubs, ids, null)
    print("\ncoach changes:\n", t.T.to_string())

    TABLES_PATH.mkdir(parents=True, exist_ok=True)
    t.to_csv(TABLES_PATH / "coach_changes.csv", index=False)
    overall.to_csv(TABLES_PATH / "coach_changes_overall.csv", header=["value"])


if __name__ == "__main__":
    main()
