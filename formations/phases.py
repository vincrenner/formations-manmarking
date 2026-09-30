"""The DFL phases, their shapes and the per-match information derived from tracking.

A phase's shape is the mean position of each of its ten outfield players over the phase
(tracking.phase_mean_positions), centred and scaled to unit spread per axis
(config.SHAPE_SCALING), so that it describes the arrangement only. Shapes are compared
by the earth mover's distance (roles.emd) after role alignment.

Line-up segments: the stretches of a half between two of a team's own substitutions. A
substitution is a player's first appearance in the tracking data later than
SUB_MIN_SECONDS into a half.

Everything derived from the tracking data is computed once by `prepare` and cached in
CACHE_PATH.
"""

from multiprocessing import Pool

import numpy as np
import pandas as pd
from tqdm import tqdm

from config import CACHE_PATH, FPS, SHAPE_SCALING, WORKERS
from formations.roles import normalize
from formations.tracking import (
    MissingTrackingError,
    OrientationError,
    frame_clock,
    match_date,
    match_phase_means,
    match_streams,
)

# DFL phase types: in possession (build-up) and the three out-of-possession blocks
TYPES = {
    "Spielaufbau": "build-up",
    "Mittelfeldpressing": "mid-block",
    "Abwehrpressing": "low-block",
}
BLOCKS = {
    "Angriffspressing": "high",
    "Mittelfeldpressing": "mid",
    "Abwehrpressing": "low",
}

# The eight formation labels we analyse; their position in this list is the class index
# `y`
F = [
    "4-2-3-1",
    "5-2-2-1",
    "4-3-3",
    "5-3-2",
    "4-4-2 (flat)",
    "5-2-1-2",
    "4-4-2 (diamond)",
    "5-4-1 (flat)",
]

# Five block classes: look-alike labels merged (4-2-3-1 = 4-4-2 flat, 5-2-2-1 = 5-4-1
# flat,
# 5-3-2 = 5-2-1-2)
MERGE = {0: 0, 4: 0, 1: 1, 7: 1, 3: 2, 5: 2, 2: 3, 6: 4}

SUB_MIN_SECONDS = (
    30  # players appearing later than this into a half came on as substitutes
)

CUT_PHASES = CACHE_PATH / "phases_cut.parquet"  # PHASES_FILE cut at the first break
PHASE_MEANS = CACHE_PATH / "phase_means.npz"
CLOCK_OFFSETS = CACHE_PATH / "clock_offsets.parquet"
SUBSTITUTIONS = CACHE_PATH / "substitutions.parquet"
MATCH_DATES = CACHE_PATH / "match_dates.parquet"


def merged(a):
    """Class indices (8 labels) -> block classes (5)."""
    return np.vectorize(MERGE.get)(np.asarray(a))


def read_phases(path):
    """A phase table with integer frames (rows without start or end frame dropped)."""
    p = pd.read_parquet(path)
    p = p[p.StartFrame.notna() & p.EndFrame.notna()].copy()
    cols = ["StartFrame", "EndFrame", "PhaseId"]
    p[cols] = p[cols].astype(int)
    return p


def load_phases():
    """All phases, out-of-possession phases cut at their first break (CUT_PHASES, written
    by scripts.cut_breaks from PHASES_FILE), with a unique `sample_id`.

    Adds `ptype` (build-up, mid-block, low-block; NaN for the high press) and `block`
    (high, mid, low; NaN in possession).
    """
    if not CUT_PHASES.exists():
        raise FileNotFoundError(f"{CUT_PHASES} missing: run scripts.cut_breaks first")
    p = read_phases(CUT_PHASES)

    # PhaseId alone is not unique: a phase with a formation change is split into two
    # rows
    # with the same PhaseId, so the start frame and the type are part of the key.
    p["sample_id"] = (
        p.MatchId
        + "_"
        + p.TeamId
        + "_"
        + p.PhaseId.astype(str)
        + "_"
        + p.StartFrame.astype(str)
        + "_"
        + p.Type
    )
    assert p.sample_id.is_unique

    p["ptype"] = p.Type.map(TYPES)
    p["block"] = p.Type.map(BLOCKS)
    return p


# ----------------------------------------------------------------------------- prepare
def _prepare_match(task):
    match_id, phases = task
    try:
        means = match_phase_means(match_id, phases)
        # possession codes are inferred from phases in which the team defends
        streams, offsets = match_streams(
            match_id, phases[phases.Type == "Mittelfeldpressing"]
        )
        date = match_date(match_id)
    except (MissingTrackingError, OrientationError, ValueError) as e:
        print(f"{match_id}: {e}")
        return {}, [], [], []

    # a substitute is a player whose first tracked frame is well into the half
    subs = []
    for (team, section), s in streams.items():
        tracked = ~np.isnan(s.pos[..., 0])
        first = s.clock[np.argmax(tracked, axis=0)][tracked.any(axis=0)]
        for c in np.sort(first[first > s.clock[0] + SUB_MIN_SECONDS]):
            subs.append(
                {
                    "MatchId": match_id,
                    "TeamId": team,
                    "section": section,
                    "clock": float(c),
                }
            )

    offs = [
        {"MatchId": match_id, "section": sec, "first_frame": f0, "clock": c}
        for sec, (f0, c) in offsets.items()
    ]
    means = {k: pos for k, (_, pos) in means.items()}
    return means, subs, offs, [{"MatchId": match_id, "date": date}]


def prepare(workers=WORKERS):
    """One pass over the tracking data: phase mean positions, substitutions, clock
    offsets and match dates."""
    CACHE_PATH.mkdir(parents=True, exist_ok=True)
    phases = load_phases()

    means, subs, offs, dates = {}, [], [], []
    tasks = list(phases.groupby("MatchId"))
    with Pool(workers) as pool:
        for m, s, o, d in tqdm(
            pool.imap_unordered(_prepare_match, tasks), total=len(tasks), desc="matches"
        ):
            means.update(m)
            subs += s
            offs += o
            dates += d

    ids = np.array(sorted(means))
    np.savez(
        PHASE_MEANS,
        sample_id=ids,
        pos=np.stack([means[k] for k in ids]).astype(np.float32),
    )
    pd.DataFrame(subs).to_parquet(SUBSTITUTIONS)
    pd.DataFrame(offs).to_parquet(CLOCK_OFFSETS)
    pd.DataFrame(dates).to_parquet(MATCH_DATES)
    print(f"{len(ids)} phase shapes, {len(subs)} substitutions, {len(dates)} matches")
    print(f"-> {CACHE_PATH}")


def phase_means():
    """{sample_id: [10, 2] mean outfield positions in metres}"""
    d = np.load(PHASE_MEANS, allow_pickle=True)
    return dict(zip(d["sample_id"], d["pos"]))


def match_offsets():
    """{MatchId: {section: (first frame, match time at it)}}"""
    off = pd.read_parquet(CLOCK_OFFSETS)
    return {
        m: {r.section: (int(r.first_frame), float(r.clock)) for r in g.itertuples()}
        for m, g in off.groupby("MatchId")
    }


def match_dates():
    """Kick-off time per MatchId (first tracking frame), timezone-naive."""
    dates = pd.read_parquet(MATCH_DATES).set_index("MatchId")["date"]
    return dates.dt.tz_localize(None)


# ------------------------------------------------------------------------------ shapes
def segment_ids(phases):
    """Line-up segment of every phase:
    MatchId_TeamId_section_<number of own substitutions before the phase>."""
    offsets = match_offsets()
    subs = pd.read_parquet(SUBSTITUTIONS)
    sub_clocks = {
        k: np.sort(g.clock.to_numpy())
        for k, g in subs.groupby(["MatchId", "TeamId", "section"])
    }

    # DFL numbers the frames of the second half from 100000
    section = np.where(
        phases.StartFrame.to_numpy() >= 100000, "secondHalf", "firstHalf"
    )
    start = np.array(
        [
            frame_clock(f, offsets[m]) if m in offsets else np.nan
            for f, m in zip(phases.StartFrame, phases.MatchId)
        ],
        dtype=float,
    )

    n_subs = [
        int((sub_clocks.get((m, t, s), np.empty(0)) <= c).sum())
        for m, t, s, c in zip(phases.MatchId, phases.TeamId, section, start)
    ]
    n_subs = pd.Series(n_subs, index=phases.index).astype(str)
    return phases.MatchId + "_" + phases.TeamId + "_" + section + "_" + n_subs


def labelled_shapes(types=("build-up", "mid-block", "low-block")):
    """Phases of the given types with one of the 8 labels and a shape, and their shapes.

    Returns:
        phases (with `y`, `seg`, `seconds`; index 0..N-1) and X [N, 10, 2], centred and
        size-normalized, rows aligned with the phases.
    """
    phases = load_phases()
    means = phase_means()
    keep = (
        phases.sample_id.isin(means)
        & phases.formation.isin(F)
        & phases.ptype.isin(types)
    )
    phases = phases[keep].copy()

    phases["y"] = phases.formation.map({f: i for i, f in enumerate(F)})
    phases["seg"] = segment_ids(phases)
    phases["seconds"] = (phases.EndFrame - phases.StartFrame) / FPS
    phases = phases.reset_index(drop=True)

    X = np.stack([means[s] for s in phases.sample_id]).astype(float)
    return phases, normalize(X, SHAPE_SCALING)


def raw_shapes(phases):
    """[N, 10, 2] mean positions in metres (own goal at -x) of the given phases."""
    means = phase_means()
    return np.stack([means[s] for s in phases.sample_id]).astype(float)
