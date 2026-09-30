"""Cut every out-of-possession phase of PHASES_FILE at its first break (formations.breaks).

    python -m scripts.cut_breaks

Writes the phase table all other steps read (CACHE_PATH/phases_cut.parquet: EndFrame set
to the first break, cut phases with less than MIN_SECONDS of intact play dropped) and
results/tables/breaks.csv (per block type: phases, share with a break, share dropped,
share of time kept).
"""

from multiprocessing import Pool

import numpy as np
import pandas as pd
from tqdm import tqdm

from config import FPS, PHASES_FILE, TABLES_PATH, WORKERS
from formations.breaks import MIN_SECONDS, phase_break
from formations.phases import BLOCKS, CUT_PHASES, read_phases
from formations.tracking import MissingTrackingError, OrientationError, match_streams


def _match_breaks(task):
    match_id, phases = task
    try:
        streams, _ = match_streams(match_id, phases)
    except (MissingTrackingError, OrientationError, ValueError) as e:
        print(f"{match_id}: {e}")
        return []
    rows = []
    for ph in phases.itertuples():
        own = [
            s
            for (team_id, _), s in streams.items()
            if team_id == ph.TeamId and s.frame_n[0] <= ph.StartFrame <= s.frame_n[-1]
        ]
        brk = phase_break(own[0], ph) if own else None
        rows.append({"Index": ph.Index, "break_frame": np.nan if brk is None else brk})
    return rows


def main():
    raw = read_phases(PHASES_FILE)
    oop = raw[raw.Type.isin(BLOCKS)]
    rows = []
    with Pool(WORKERS) as pool:
        tasks = list(oop.groupby("MatchId"))
        for r in tqdm(pool.imap_unordered(_match_breaks, tasks), total=len(tasks)):
            rows += r
    br = pd.DataFrame(rows).set_index("Index").break_frame.reindex(raw.index)

    cut = raw.copy()
    has_break = br.notna().to_numpy()
    cut.loc[has_break, "EndFrame"] = br[has_break].astype(int)
    intact = (cut.EndFrame - cut.StartFrame) / FPS
    drop = has_break & (intact < MIN_SECONDS).to_numpy()
    CUT_PHASES.parent.mkdir(parents=True, exist_ok=True)
    cut[~drop].reset_index(drop=True).to_parquet(CUT_PHASES, index=False)

    # summary per block type
    before = (raw.EndFrame - raw.StartFrame) / FPS
    df = pd.DataFrame(
        {
            "block": raw.Type.map(BLOCKS),
            "brk": has_break,
            "drop": drop,
            "before": before,
            "after": np.where(drop, 0.0, intact),
        }
    )[raw.Type.isin(BLOCKS).to_numpy()]
    summary = df.groupby("block").agg(
        phases=("brk", "size"),
        with_break=("brk", "mean"),
        dropped=("drop", "mean"),
        seconds_before=("before", "sum"),
        seconds_after=("after", "sum"),
    )
    summary["time_kept"] = summary.seconds_after / summary.seconds_before
    summary = summary.loc[["high", "mid", "low"]]
    TABLES_PATH.mkdir(parents=True, exist_ok=True)
    summary.to_csv(TABLES_PATH / "breaks.csv")
    print(
        f"{len(raw)} phases -> {(~drop).sum()} ({drop.sum()} dropped) -> {CUT_PHASES}"
    )
    print(summary.round(3).to_string())


if __name__ == "__main__":
    main()
