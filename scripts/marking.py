"""Man-marking in the out-of-possession phases: features, fit and scoring of the marking
HMM (formations/marking_hmm.py).

    python -m scripts.marking features
    python -m scripts.marking fit [--iters 20] [--resume]
    python -m scripts.marking score

features: per-frame features of the mid-block and of all out-of-possession phases.
fit: EM on the mid-block, 20% of the matches held out.
score: occupancies of the mid-block (with the fitted slots), and of all blocks with
frozen parameters, observed and against placebo attackers.

Caches in CACHE_PATH/hmm: mid/ (mid-block features, the fitted model), blocks/ (features
of the high press, mid-block and low block; occupancies). Placebo attackers, scored on
the mid-block with the same frozen parameters: `null` the opponents shifted circularly
in time by half the phase (positions and density kept, coupling in time lost), `mirror`
the opponents reflected left-right (same timing and depth, wrong lateral pairing),
`mates` the defenders' own teammates (same block, same common movement).

Tables: results/tables/marking_states.csv (share of mid-block defender-time per state),
marking_clubs.csv (per club), marking_lines.csv (per line).
"""

import argparse
import json
from multiprocessing import Pool

import numpy as np
import pandas as pd
from tqdm import tqdm

from config import CACHE_PATH, CLUBS_FILE, TABLES_PATH, WORKERS
from formations.marking_hmm import (
    MarkingHMM,
    extract,
    habit_slots,
    load_features,
    split_matches,
)
from formations.phases import load_phases

HMM = CACHE_PATH / "hmm"
MID = HMM / "mid"  # mid-block phases: the fit
BLOCKS = HMM / "blocks"  # all out-of-possession phases: scoring with frozen parameters
MODEL = MID / "model.json"

# attacker arrays in the feature cache: the real opponents and three placebos
ATTACKERS = {"observed": "O", "null": "O_null", "mirror": "O_mirror", "mates": "D"}


def cmd_features(a):
    p = load_phases()
    p = p[p.block.notna()]  # out of possession
    extract(p[p.block == "mid"], MID, a.workers)
    extract(p, BLOCKS, a.workers)

    # placebo attackers: mirrored left-right, and shifted in time by half the phase
    O = np.load(BLOCKS / "O.npy")
    np.save(BLOCKS / "O_mirror.npy", O * np.array([1, -1], dtype=O.dtype))
    idx = pd.read_parquet(BLOCKS / "index.parquet")
    for o, T in zip(idx.offset, idx["T"]):
        O[o : o + T] = np.roll(O[o : o + T], T // 2, axis=0)
    np.save(BLOCKS / "O_null.npy", O)
    del O

    # habitual slots: over the mid-block only (fit), and per block type (scoring)
    mid_groups = np.zeros(len(pd.read_parquet(MID / "index.parquet")), int)
    block_groups = idx.sample_id.map(p.set_index("sample_id").block).to_numpy()
    for d, groups in ((MID, mid_groups), (BLOCKS, block_groups)):
        i, feats = load_features(d)
        slots = habit_slots(feats, i, np.load(d / "pid.npy"), groups)
        np.save(d / "habit_slots.npy", slots)


def cmd_fit(a):
    idx, feats = load_features(MID)
    train, test = split_matches(idx)
    model = MarkingHMM()
    model.init_slots(feats, idx, np.load(MID / "habit_slots.npy"))
    fit_path, done = MID / "fit.json", []

    # continue from the last checkpoint (parameters and slots)
    if a.resume and MODEL.exists():
        model.load(MODEL)
        done = json.load(open(fit_path))["history"]
        print(f"resumed after {len(done)} iterations", flush=True)
    print(f"{len(train)} training phases, {len(test)} held-out phases", flush=True)

    def checkpoint(hist):  # saved every iteration, so a killed run can resume
        model.save(MODEL)
        json.dump(dict(history=done + hist, heldout=None), open(fit_path, "w"))

    iters = max(a.iters - len(done), 0)
    log = lambda s: print(s, flush=True)
    hist = done + model.fit(
        feats, idx, train, iters=iters, log=log, checkpoint=checkpoint
    )

    held = model.loglik(feats, idx, test)
    print(f"held-out log-lik per frame: {held:.4f}")
    model.save(MODEL)
    json.dump(dict(history=hist, heldout=held), open(fit_path, "w"))


# ------------------------------------------------------------------------------ scoring
_G = {}


def _init(source, attackers):
    """Worker set-up.

    source "mid": the fit's phases with the fitted slots; "blocks": all out-of-
    possession phases, slots re-estimated from each phase's own frames.
    """
    idx, feats = load_features(MID if source == "mid" else BLOCKS, ATTACKERS[attackers])
    m = MarkingHMM()
    m.load(MODEL, slots=source == "mid")
    m.no_self = attackers == "mates"
    if source == "blocks":
        m.anchor = np.load(BLOCKS / "habit_slots.npy")
        m.slots = np.zeros((len(idx), 10, 2))
    _G.update(idx=idx, feats=feats, model=m, source=source)


def _score_batch(batch):
    """Occupancies of a batch of phases (for the blocks, the zonal slots are estimated
    first, with all other parameters frozen)."""
    idx, feats, m = _G["idx"], _G["feats"], _G["model"]
    if _G["source"] == "blocks":
        m.update_slots(feats, idx, batch, m.slots)
    gamma = m.posteriors(feats, idx, batch)[0]
    return pd.DataFrame(m.occupancies_from(gamma, feats, idx, batch))


def score(source, attackers, phases, workers):
    """Occupancies (one row per phase and defender) of the given phases, in parallel."""
    d = MID if source == "mid" else BLOCKS
    idx = pd.read_parquet(d / "index.parquet")
    batches = MarkingHMM.batches(idx, phases, max_frames=100_000)
    with Pool(workers, initializer=_init, initargs=(source, attackers)) as pool:
        jobs = pool.imap_unordered(_score_batch, batches)
        occ = pd.concat(tqdm(jobs, total=len(batches), desc=f"{source} {attackers}"))
    occ = occ.sort_values(["phase", "defender"], ignore_index=True)

    x_rank = np.load(d / "x_rank.npy")
    occ["x_rank"] = x_rank[occ.phase.to_numpy(), occ.defender.to_numpy()]
    return occ


def lines(occ, formation):
    """Line of each defender, by depth rank.

    The back line is as many of the deepest players as the label's first digit says
    (4-2-3-1: four), the forwards as many of the highest as its last digit says (one);
    the rest is midfield.
    """
    f = occ.sample_id.map(formation)
    back = f.str[0].astype(int)
    front = f.str.split(" ").str[0].str.split("-").str[-1].astype(int)
    is_front = occ.x_rank >= 10 - front
    return np.where(occ.x_rank < back, "back", np.where(is_front, "front", "midfield"))


def cmd_score(a):
    names = {c["dfl_id"]: c["name"] for c in json.load(open(CLUBS_FILE))}
    phases = load_phases().set_index("sample_id")

    # mid-block, with the slots of the fit
    n_mid = len(pd.read_parquet(MID / "index.parquet"))
    occ = score("mid", "observed", np.arange(n_mid), a.workers)
    occ.to_parquet(MID / "occupancy.parquet")

    # per phase: mean over its ten defenders
    ph = (
        occ.groupby("sample_id")
        .agg(
            man=("man", "mean"),
            zonal=("zonal", "mean"),
            press=("press", "mean"),
            roam=("roam", "mean"),
            recovery=("recovery", "mean"),
            T=("T", "first"),
        )
        .reset_index()
    )
    ph = ph.join(phases[["MatchId", "TeamId", "formation"]], on="sample_id")
    ph["club"] = ph.TeamId.map(names)
    ph.to_parquet(MID / "phases.parquet")

    # share of defender-time per state (the 26% man-marking of the abstract)
    shares = occ[["man", "zonal", "press", "roam", "recovery"]].mean()
    print(
        f"mid-block: {len(occ)} defender-phases; share of defender-time per state:",
        shares.round(3).to_dict(),
    )
    TABLES_PATH.mkdir(parents=True, exist_ok=True)
    shares.rename("share").to_csv(TABLES_PATH / "marking_states.csv")

    # per club, phases weighted by their length
    def club_row(g):
        return pd.Series(
            dict(
                phases=len(g),
                man=np.average(g.man, weights=g["T"]),
                man_press=np.average(g.man + g.press, weights=g["T"]),
            )
        )

    clubs = ph.groupby("club").apply(club_row)
    clubs = clubs.sort_values("man_press", ascending=False)
    print("\nper club (phase-length weighted):\n", clubs.round(3).to_string())
    clubs.to_csv(TABLES_PATH / "marking_clubs.csv")

    # per line (back, midfield, front) of the label
    occ = occ[occ.sample_id.map(phases.formation).str.match(r"^\d-\d")].copy()
    occ["line"] = lines(occ, phases.formation)
    by_line = (
        occ.assign(man_press=occ.man + occ.press)
        .groupby("line")[["man", "man_press"]]
        .mean()
    )
    print("\nby line:\n", by_line.round(3).to_string())
    by_line.to_csv(TABLES_PATH / "marking_lines.csv")

    # all blocks with frozen parameters; placebo attackers on the mid-block only
    bidx = pd.read_parquet(BLOCKS / "index.parquet")
    mid = np.flatnonzero(bidx.sample_id.map(phases.block).eq("mid").to_numpy())
    for attackers in ATTACKERS:
        path = BLOCKS / f"occupancy_{attackers}.parquet"
        if not path.exists():
            todo = np.arange(len(bidx)) if attackers in ("observed", "null") else mid
            score("blocks", attackers, todo, a.workers).to_parquet(path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["features", "fit", "score"])
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument(
        "--resume",
        action="store_true",
        help="fit: continue from the saved checkpoint up to --iters in total",
    )
    ap.add_argument("--workers", type=int, default=WORKERS)
    a = ap.parse_args()

    if a.command == "features":
        cmd_features(a)
    elif a.command == "fit":
        cmd_fit(a)
    else:
        cmd_score(a)
