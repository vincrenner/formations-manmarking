"""DFL tracking data: loading, direction of play and continuous per-team streams.

Direction of play: teams switch sides at half-time, and within a half the side is
unambiguous once averaged over the whole half (the two teams' mean x are 9-13 m apart in
every half). Per frame, the order of the two team centroids is not reliable, so
orientation is always determined per half, never per frame.

`match_streams` gives, per team and half, the team's outfield players rotated into its
direction of play at 5 Hz, with ball possession, ball status and the ball position per
frame. Ball possession: DFL codes it per frame as "1" / "2" (home / away); which team is
which is inferred from out-of-possession phases, during which the observed team's
opponent has the ball. The goalkeeper is the team's deepest player by median x (over the
half, or for a phase over the phase).
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from config import BALL_ID, FPS, MIN_CENTROID_GAP, MIN_COVERAGE, TRACKING_DATA_PATH

STEP = 5  # every 5th frame, i.e. 5 Hz
COLUMNS = [
    "section",
    "team_id",
    "person_id",
    "frame_n",
    "x",
    "y",
    "ball_possession",
    "ball_status",
]
N_OUTFIELD = 10


class MissingTrackingError(Exception):
    pass


class OrientationError(Exception):
    pass


def tracking_path(match_id):
    """Path of a match's tracking file; raises MissingTrackingError if it is missing or
    empty."""
    path = TRACKING_DATA_PATH / match_id / "tracking.parquet"
    if not path.exists():
        raise MissingTrackingError(f"{match_id}: {path} does not exist")
    if pq.ParquetFile(path).metadata.num_rows == 0:
        raise MissingTrackingError(f"{match_id}: {path} is empty")
    return path


def load_match(match_id):
    """All tracking rows of a match (players and ball), sorted by frame."""
    tracking = pd.read_parquet(tracking_path(match_id), columns=COLUMNS)
    return tracking.sort_values("frame_n", kind="stable", ignore_index=True)


def match_date(match_id):
    """Timestamp of the first tracking frame of a match."""
    f = pq.ParquetFile(tracking_path(match_id))
    return pd.Timestamp(f.read_row_group(0, columns=["timestamp"]).column(0)[0].as_py())


# -------------------------------------------------------------------------- orientation
def compute_orientation(tracking, min_gap=MIN_CENTROID_GAP):
    """Direction of play for every (section, team_id) of a match.

    Within a section, the team with the lower mean x defends the goal at -x and attacks
    toward +x (direction = +1); the other team gets direction = -1. Multiplying x and y
    by a team's direction rotates the pitch by 180 degrees so that the team attacks
    toward +x (a left-back stays on the left).

    Raises OrientationError if the teams' mean x are less than `min_gap` apart in a
    section, or if a team does not switch sides between the halves.
    """
    players = tracking[tracking.team_id != BALL_ID]
    mean_x = players.groupby(["section", "team_id"]).x.mean().unstack("team_id")
    if mean_x.shape[1] != 2:
        raise OrientationError(f"expected 2 teams, found {list(mean_x.columns)}")

    rows = []
    for section, team_mean_x in mean_x.iterrows():
        low, high = team_mean_x.idxmin(), team_mean_x.idxmax()
        gap = team_mean_x[high] - team_mean_x[low]
        if not gap >= min_gap:
            raise OrientationError(f"{section}: team mean x only {gap:.1f} m apart")
        rows.append(
            {"section": section, "team_id": low, "direction": 1, "centroid_gap": gap}
        )
        rows.append(
            {"section": section, "team_id": high, "direction": -1, "centroid_gap": gap}
        )
    orientation = pd.DataFrame(rows)

    # sanity check: every team must attack the other way after half-time
    sides = orientation.pivot(index="team_id", columns="section", values="direction")
    both_halves = {"firstHalf", "secondHalf"} <= set(sides.columns)
    if both_halves and (sides.firstHalf == sides.secondHalf).any():
        raise OrientationError("a team does not switch sides at half-time")
    return orientation


def directions_by_team(orientation):
    """{team_id: {section: direction}}"""
    return {
        team_id: dict(zip(g.section, g.direction))
        for team_id, g in orientation.groupby("team_id")
    }


# --------------------------------------------------------------------------- match time
def clock_offsets(frames):
    """{section: (first frame, match time [s] at that frame)}: the second half starts
    where the first one ended."""
    bounds = frames.groupby("section").frame_n.agg(["min", "max"])
    offsets, t = {}, 0.0
    for section in ("firstHalf", "secondHalf"):
        if section in bounds.index:
            offsets[section] = (int(bounds.loc[section, "min"]), t)
            t += (bounds.loc[section, "max"] - bounds.loc[section, "min"] + 1) / FPS
    return offsets


def frame_clock(frame_n, offsets):
    """Match time [s] of frame numbers (DFL numbers the halves from 10000 and
    100000)."""
    frame_n = np.asarray(frame_n)
    second = offsets.get("secondHalf", (np.inf, 0.0))
    first = offsets["firstHalf"]
    return np.where(
        frame_n >= second[0],
        (frame_n - second[0]) / FPS + second[1],
        (frame_n - first[0]) / FPS + first[1],
    )


# ---------------------------------------------------------------------------- positions
def team_positions(tracking, directions, section, frame0, n, team_id):
    """[n, P, 2] positions of a team's players in a half, rotated so the team attacks
    toward +x (NaN where not tracked), and the person ids [P]."""
    rows = tracking[(tracking.section == section) & (tracking.team_id == team_id)]
    p, person_id = pd.factorize(rows.person_id, sort=True)
    t = rows.frame_n.to_numpy() - frame0
    sign = directions[team_id][section]
    full = np.full((n, len(person_id), 2), np.nan)
    full[t, p, 0] = rows.x.to_numpy() * sign
    full[t, p, 1] = rows.y.to_numpy() * sign
    return full, person_id.to_numpy()


def phase_mean_positions(full, frame0, person_id, phases):
    """Every outfield player's mean position over a phase.

    These are EFPI's segment positions (Bauer et al. 2023, eq. 2).

    Players tracked in less than MIN_COVERAGE of the phase are dropped, the deepest
    remaining one (median x) is the goalkeeper, and of more than ten outfield players
    the ten tracked longest are kept.

    Returns:
        {sample_id: (person ids [10], mean positions [10, 2])}, only for phases with at
        least ten outfield players.
    """
    out = {}
    for row in phases.itertuples():
        seg = full[row.StartFrame - frame0 : row.EndFrame - frame0]
        if not len(seg):
            continue

        # players who were on the pitch for most of the phase
        coverage = (~np.isnan(seg[..., 0])).mean(axis=0)
        players = np.flatnonzero(coverage >= MIN_COVERAGE)
        if len(players) < N_OUTFIELD + 1:
            continue

        # drop the goalkeeper (deepest player); keep the ten tracked longest
        median_x = np.nanmedian(seg[:, players, 0], axis=0)
        outfield = np.delete(players, np.argmin(median_x))
        outfield = outfield[np.argsort(-coverage[outfield], kind="stable")[:N_OUTFIELD]]
        out[row.sample_id] = (person_id[outfield], np.nanmean(seg[:, outfield], axis=0))
    return out


def match_phase_means(match_id, phases):
    """{sample_id: (person ids, mean positions [10, 2])} of the match's phases (any
    phase type)."""
    tracking = load_match(match_id)
    directions = directions_by_team(compute_orientation(tracking))
    frames = tracking.drop_duplicates("frame_n")[["section", "frame_n"]]
    players = tracking[tracking.team_id != BALL_ID]
    means = {}
    for section, (frame0, _) in clock_offsets(frames).items():
        n = (
            int(frames[frames.section == section].frame_n.max()) - frame0 + 1
        )  # frames in this half
        for team_id in sorted(set(players.team_id)):
            full, person_id = team_positions(
                players, directions, section, frame0, n, team_id
            )
            in_half = (phases.StartFrame >= frame0) & (phases.StartFrame < frame0 + n)
            sel = phases[(phases.TeamId == team_id) & in_half]
            means.update(phase_mean_positions(full, frame0, person_id, sel))
    return means


# ------------------------------------------------------------------------------ streams
@dataclass
class TeamStream:
    """One team in one half, at 5 Hz. Positions are rotated so that the team attacks
    toward +x, in metres, NaN where not tracked; T frames, P outfield players."""

    match_id: str
    team_id: str
    section: str
    frame_n: np.ndarray  # [T] every STEP-th frame of the half
    clock: np.ndarray  # [T] match time [s], the second half continuing the first
    pos: np.ndarray  # [T, P, 2] outfield players
    person_id: np.ndarray  # [P]
    goalkeeper: str
    has_ball: np.ndarray  # [T] the team is in possession
    alive: np.ndarray  # [T] the ball is in play
    ball: np.ndarray = None  # [T, 2] ball position, rotated like `pos`


def possession_codes(frames, match_phases, teams):
    """{team_id: its DFL ball_possession code ("1" / "2")}, from out-of-possession
    phases (the opponent has the ball).

    Args:
        teams: The match's two team ids.
    """
    code = frames.set_index("frame_n").ball_possession.astype(str)
    own = {}
    for team_id, rows in match_phases.groupby("TeamId"):
        # while the team defends, the most frequent code is the opponent's
        in_phases = np.concatenate(
            [np.arange(r.StartFrame, r.EndFrame) for r in rows.itertuples()]
        )
        opponent_code = code.reindex(in_phases).value_counts().idxmax()
        own[team_id] = {"1": "2", "2": "1"}[opponent_code]
    if len(own) == 1:  # only one team has phases: the other one has the other code
        ((team_id, value),) = own.items()
        own.update({t: {"1": "2", "2": "1"}[value] for t in teams if t != team_id})
    if sorted(own) != sorted(teams) or len(set(own.values())) != 2:
        raise ValueError(f"cannot infer the possession codes from the phases: {own}")
    return own


def match_streams(match_id, match_phases, step=STEP):
    """Streams of both teams in both halves of a match.

    Args:
        match_phases: The match's out-of-possession phases, for the possession codes.

    Returns:
        ({(team_id, section): TeamStream}, clock offsets (see clock_offsets)).
    """
    tracking = load_match(match_id)
    directions = directions_by_team(compute_orientation(tracking))
    frames = tracking.drop_duplicates("frame_n")[
        ["section", "frame_n", "ball_possession", "ball_status"]
    ]
    teams = sorted(set(tracking.team_id.unique()) - {BALL_ID})
    codes = possession_codes(frames, match_phases, teams)
    offsets = clock_offsets(frames)

    streams = {}
    players = tracking[tracking.team_id != BALL_ID]
    ball_rows = tracking[tracking.team_id == BALL_ID].drop_duplicates("frame_n")
    for section, (frame0, _) in offsets.items():
        # per-frame arrays of the half, indexed by frame_n - frame0
        section_frames = frames[frames.section == section]
        n = int(section_frames.frame_n.max()) - frame0 + 1
        t = section_frames.frame_n.to_numpy() - frame0
        possession = np.full(n, "", dtype=object)
        possession[t] = section_frames.ball_possession.astype(str).to_numpy()
        alive = np.zeros(n, dtype=bool)
        alive[t] = section_frames.ball_status.astype(str).eq("1").to_numpy()
        ball = np.full((n, 2), np.nan)
        b = ball_rows[ball_rows.section == section]
        ball[b.frame_n.to_numpy() - frame0] = b[["x", "y"]].to_numpy()

        for team_id in codes:
            full, person_id = team_positions(
                players, directions, section, frame0, n, team_id
            )
            sign = directions[team_id][section]

            # the goalkeeper is the deepest of the players who played most of the half
            coverage = (~np.isnan(full[..., 0])).mean(axis=0)
            candidates = np.flatnonzero(coverage >= MIN_COVERAGE)
            goalkeeper = candidates[
                np.argmin(np.nanmedian(full[:, candidates, 0], axis=0))
            ]
            keep = np.delete(np.arange(len(person_id)), goalkeeper)

            idx = np.arange(0, n, step)  # downsample to 5 Hz
            frame_n = idx + frame0
            streams[(team_id, section)] = TeamStream(
                match_id=match_id,
                team_id=team_id,
                section=section,
                frame_n=frame_n,
                clock=frame_clock(frame_n, offsets),
                pos=full[idx][:, keep].astype(np.float32),
                person_id=person_id[keep],
                goalkeeper=person_id[goalkeeper],
                has_ball=possession[idx] == codes[team_id],
                alive=alive[idx],
                ball=(ball[idx] * sign).astype(np.float32),
            )
    return streams, offsets
