"""Validity of the man-marking measure (mid-block): split-half reliability of the club
ranking and placebo attackers.

    python -m scripts.marking_checks [--splits 500]

Reliability: each club's matches are split at random into two halves, the club's man
share (phase-length weighted) is computed per half, and the two rankings are compared
(Spearman over the clubs; Spearman-Brown for the full season). Placebos (scripts.marking
score): the same frozen model against attackers that should not be marked (time-shifted
opponents, mirrored opponents, own teammates). Man shares from all out-of-possession
phases scored with frozen parameters (CACHE_PATH/hmm/blocks). Writes
results/tables/marking_{reliability,placebo}.csv.
"""

import argparse
import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from config import CLUBS_FILE, TABLES_PATH
from formations.phases import load_phases
from scripts.marking import ATTACKERS, BLOCKS

# the attacker arrays of scripts.marking, as named in the table
NAMES = {
    "observed": "observed",
    "null": "time shift",
    "mirror": "mirrored opponents",
    "mates": "teammates",
}


def reliability(ph, cols, splits, seed=0):
    """Split-half reliability of the club ranking by each measure in cols, one row per
    random split and measure."""
    rng = np.random.default_rng(seed)
    tm = ph[["TeamId", "MatchId"]].drop_duplicates()

    def first_half(matches):  # a random half of a club's matches
        return rng.permutation(len(matches)) < len(matches) // 2

    def club_means(matches, col):  # phase-length weighted mean per club
        g = ph.merge(matches, on=["TeamId", "MatchId"]).groupby("TeamId")
        return g.apply(lambda d: np.average(d[col], weights=d["T"]))

    rows = []
    for s in range(splits):
        half = tm.assign(h=tm.groupby("TeamId").MatchId.transform(first_half))
        for col in cols:
            a = club_means(half[half.h], col)
            b = club_means(half[~half.h], col)
            r = spearmanr(a, b.reindex(a.index)).correlation
            top3 = len(set(a.nlargest(3).index) & set(b.nlargest(3).index))
            rows.append(
                dict(
                    split=s,
                    measure=col,
                    rho_half=r,
                    rho_full=2 * r / (1 + r),  # Spearman-Brown: the full season
                    top3_overlap=top3,
                )
            )
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", type=int, default=500)
    args = ap.parse_args()
    pd.set_option("display.width", 200)
    names = {c["dfl_id"]: c["name"] for c in json.load(open(CLUBS_FILE))}

    # occupancies of the mid-block phases, per kind of attacker
    phases = load_phases()
    mid = phases[phases.block == "mid"][["sample_id", "MatchId", "TeamId"]]
    occ = {
        k: pd.read_parquet(BLOCKS / f"occupancy_{k}.parquet").merge(mid, on="sample_id")
        for k in ATTACKERS
    }

    # 1. reliability of the club ranking, by the man share and by the man share above
    #    the time-shift null
    def per_phase(o):
        return o.groupby("sample_id").agg(man=("man", "mean"), T=("T", "first"))

    ph = per_phase(occ["observed"])
    ph = ph.join(per_phase(occ["null"]).man.rename("man_null"))
    ph = ph.join(mid.set_index("sample_id")).reset_index()
    ph["excess"] = ph.man - ph.man_null
    r = reliability(ph, ["man", "excess"], args.splits)
    s = r.groupby("measure").agg(
        rho_half=("rho_half", "median"),
        rho_half_p05=("rho_half", lambda x: x.quantile(0.05)),
        rho_full=("rho_full", "median"),
        top3_same_mean=("top3_overlap", "mean"),
        top3_all_three=("top3_overlap", lambda x: (x == 3).mean()),
    )
    print(f"{len(ph)} mid-block phases")
    print("split-half reliability of the club ranking (median over splits):")
    print(s.round(3).to_string())
    TABLES_PATH.mkdir(parents=True, exist_ok=True)
    s.to_csv(TABLES_PATH / "marking_reliability.csv")

    # 2. placebo attackers: how much "man-marking" does the model find against them?
    rows, clubs = [], {}
    for k, o in occ.items():
        rows.append(
            dict(
                attackers=NAMES[k],
                man=np.average(o.man, weights=o["T"]),
                man_unbypassed=np.average(o.man_unbypassed, weights=o["T"]),
                defenders_mostly_man=np.average(o.man > 0.5, weights=o["T"]),
            )
        )
        clubs[NAMES[k]] = o.groupby("TeamId").apply(
            lambda d: np.average(d.man, weights=d["T"])
        )
    t = pd.DataFrame(rows).set_index("attackers")
    clubs = pd.DataFrame(clubs).rename(index=names)
    t["times_less_than_observed"] = t.loc["observed", "man"] / t.man

    # does the placebo share follow the club ranking, and does subtracting it change it?
    t["club_rho_with_observed"] = [
        spearmanr(clubs.observed, clubs[c]).correlation for c in t.index
    ]
    for c in t.index.drop("observed"):
        t.loc[c, "club_rho_excess_vs_observed"] = spearmanr(
            clubs.observed, clubs.observed - clubs[c]
        ).correlation
    print(
        "\nplacebo attackers, mid-block, defender-time shares:\n",
        t.round(3).to_string(),
    )
    t.to_csv(TABLES_PATH / "marking_placebo.csv")


if __name__ == "__main__":
    main()
