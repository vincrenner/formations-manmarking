"""Is the formation label a line-up? Label changes against own substitutions and half-
time.

    python -m scripts.label_lineup

A label change: two consecutive mid-block phases of a team with different formations;
the change lies between the end of the earlier and the start of the later phase. Changes
are matched one-to-one (closest first) to the team's own substitutions and the start of
the second half within TOLERANCE seconds (match time). Chance: as many events per
team-match placed uniformly at random (20 draws). Also: the share of line-up segments
(stretches between two own substitutions or half-time) whose mid-block phases carry a
single label, and the share of build-up phases that carry the label of the team's
nearest out-of-possession phase. Writes results/tables/label_lineup.csv.
"""

import numpy as np
import pandas as pd

from config import TABLES_PATH
from formations.phases import (
    CLOCK_OFFSETS,
    SUBSTITUTIONS,
    load_phases,
    match_offsets,
    segment_ids,
)
from formations.tracking import frame_clock

TOLERANCE = 180  # [s]


def label_changes(match_phases, offsets):
    """One row per label change of each team in a match.

    The change happened somewhere between the end of the last phase with the old label
    and the start of the first phase with the new one: the interval [lo, hi] (match
    time).
    """
    rows = []
    for team_id, phases in match_phases.groupby("TeamId"):
        phases = phases.sort_values("StartFrame")
        start = frame_clock(phases.StartFrame.to_numpy(), offsets)
        end = frame_clock(phases.EndFrame.to_numpy() - 1, offsets)
        labels = phases.formation.to_numpy()
        second = phases.StartFrame.to_numpy() >= offsets.get("secondHalf", (np.inf,))[0]
        for i in np.flatnonzero(labels[1:] != labels[:-1]):
            rows.append(
                {
                    "TeamId": team_id,
                    "lo": end[i],
                    "hi": start[i + 1],
                    "before": labels[i],
                    "after": labels[i + 1],
                    "halftime": bool(second[i + 1] and not second[i]),
                }
            )
    return rows


def match_events(events, changes, tolerance):
    """(number of matched events, matched flag per change) of one team-match.

    Events and changes are matched one-to-one, closest pairs first.
    """
    if not len(events) or not len(changes):
        return 0, np.zeros(len(changes), dtype=bool)

    # distance of each event to each change interval (0 inside the interval)
    d = np.asarray(events)[:, None]
    before = np.maximum(changes.lo.to_numpy()[None] - d, 0)
    after = np.maximum(d - changes.hi.to_numpy()[None], 0)
    gap = before + after

    pairs = sorted(zip(*np.nonzero(gap <= tolerance)), key=lambda ij: gap[ij])
    used_e, used_c = set(), set()
    for i, j in pairs:
        if i not in used_e and j not in used_c:
            used_e.add(i)
            used_c.add(j)
    hit = np.zeros(len(changes), dtype=bool)
    hit[list(used_c)] = True
    return len(used_e), hit


def evaluate(events, changes, team_matches, tolerance, rng=None):
    """Precision and recall of events (e.g. substitutions) as a detector of label
    changes.

    team_matches: MatchId, TeamId, duration. With rng, the events are replaced by as
    many uniformly random times (chance level).
    """
    tp, n_events, hits = 0, 0, []
    ev = events.groupby(["MatchId", "TeamId"]).clock.apply(list).to_dict()
    chg = dict(list(changes.groupby(["MatchId", "TeamId"])))
    for row in team_matches.itertuples():
        key = (row.MatchId, row.TeamId)
        e = ev.get(key, [])
        if rng is not None:
            e = list(rng.uniform(0, row.duration, len(e)))
        c = chg.get(key, pd.DataFrame(columns=["lo", "hi", "halftime"]))
        matched, hit = match_events(e, c, tolerance)
        tp += matched
        n_events += len(e)
        hits += list(hit)
    return {
        "precision": tp / n_events if n_events else np.nan,
        "recall": np.mean(hits) if hits else np.nan,
        "events_per_team_match": n_events / len(team_matches),
    }


def main():
    allp = load_phases()
    offsets = match_offsets()
    phases = allp[(allp.Type == "Mittelfeldpressing") & allp.MatchId.isin(offsets)]

    # 1. label changes between consecutive mid-block phases
    changes = [
        dict(MatchId=m, **r)
        for m, g in phases.groupby("MatchId")
        for r in label_changes(g, offsets[m])
    ]
    changes = pd.DataFrame(changes)

    # team-matches with their duration (end of the last labelled phase, match time)
    tm = phases.groupby(["MatchId", "TeamId"]).EndFrame.max().reset_index()
    tm["duration"] = [
        float(frame_clock([e - 1], offsets[m])[0])
        for m, e in zip(tm.MatchId, tm.EndFrame)
    ]

    # 2. how many of them coincide with an own substitution or half-time?
    subs = pd.read_parquet(SUBSTITUTIONS)[["MatchId", "TeamId", "clock"]]
    off = pd.read_parquet(CLOCK_OFFSETS)
    second_half = off[off.section == "secondHalf"][["MatchId", "clock"]]
    halftime = tm[["MatchId", "TeamId"]].merge(second_half, on="MatchId")
    candidates = {
        "own substitutions": subs,
        "half-time only": halftime,
        "own substitutions + half-time": pd.concat([subs, halftime]),
    }
    rows = []
    for name, events in candidates.items():
        r = evaluate(events, changes, tm, TOLERANCE)
        chance = [
            evaluate(events, changes, tm, TOLERANCE, rng=np.random.default_rng(k))
            for k in range(20)
        ]
        rows.append(
            dict(
                events=name,
                tolerance_s=TOLERANCE,
                recall=r["recall"],
                precision=r["precision"],
                chance_recall=np.mean([c["recall"] for c in chance]),
                events_per_team_match=r["events_per_team_match"],
            )
        )
    t = pd.DataFrame(rows)

    # 3. line-up segments (between substitutions) that carry a single label
    n_labels = phases.assign(seg=segment_ids(phases)).groupby("seg").formation.nunique()
    single = n_labels.eq(1).mean()

    # 4. in and out of possession: label of each build-up phase vs the label of the
    #    team's nearest out-of-possession phase in the same match
    build_up = allp[(allp.Type == "Spielaufbau") & allp.MatchId.isin(offsets)]
    oop = allp[allp.block.notna()]
    same = []
    for (m, team), g in build_up.groupby(["MatchId", "TeamId"]):
        defending = oop[(oop.MatchId == m) & (oop.TeamId == team)]
        if defending.empty:
            continue
        centre = ((g.StartFrame + g.EndFrame) / 2).to_numpy()
        centre_oop = ((defending.StartFrame + defending.EndFrame) / 2).to_numpy()
        nearest = np.abs(centre[:, None] - centre_oop[None]).argmin(1)
        same += list(g.formation.to_numpy() == defending.formation.to_numpy()[nearest])

    print(
        f"{phases.MatchId.nunique()} matches, {len(tm)} team-matches, "
        f"{len(changes)} label changes ({changes.halftime.mean():.0%} at half-time, "
        f"{len(changes) / len(tm):.2f} per team-match)"
    )
    print(t.round(3).to_string(index=False))
    print(f"line-up segments with a single label: {single:.1%}")
    print(
        "build-up phases with the label of the nearest out-of-possession phase:",
        f"{np.mean(same):.1%}",
    )

    TABLES_PATH.mkdir(parents=True, exist_ok=True)
    t = t.assign(
        single_label_segments=single,
        same_label_in_possession=np.mean(same),
        n_changes=len(changes),
    )
    t.to_csv(TABLES_PATH / "label_lineup.csv", index=False)


if __name__ == "__main__":
    main()
