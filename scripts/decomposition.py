"""What explains a team's arrangement? Noise-corrected nested decomposition of the EMD
between phase shapes.

    python -m scripts.decomposition [--workers 20]

Every mid-block and build-up phase with one of the 8 labels is one observation: its
size-normalized mean shape. The EMD between all pairs of phases of a type (cached in
CACHE_PATH/emd_<type>.npy, also used by scripts.instability) is split into nested terms,
formation label, team, team-match and line-up segment (between two own substitutions),
with the phase-to-phase noise within a segment as residual; in two orders (label first,
team first). Shares are noise-corrected (formations/decomposition.py). Writes
results/tables/decomposition.csv.
"""

import argparse
import warnings

import pandas as pd

from config import CACHE_PATH, TABLES_PATH, WORKERS
from formations.decomposition import emd_matrix, noise_corrected, sequential_shares
from formations.phases import labelled_shapes

warnings.filterwarnings("ignore")

# the nested terms, in the order they enter; label and team are swapped in the second
# order, which gives the label's share beyond the team's identity
ORDERS = {
    "label first": ["label", "TeamId", "team_match", "seg"],
    "team first": ["TeamId", "label", "team_match", "seg"],
}


def emd_path(ptype):
    """Cache of the EMD matrix of all labelled phases of a type."""
    return CACHE_PATH / f"emd_{ptype.replace('-', '')}.npy"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=WORKERS)
    a = ap.parse_args()

    phases, X = labelled_shapes(("build-up", "mid-block"))
    rows = []
    for ptype in ("mid-block", "build-up"):
        m = (phases.ptype == ptype).to_numpy()
        d = phases[m].reset_index(drop=True)
        d["label"] = d.y.astype(str)
        d["team_match"] = d.MatchId + "_" + d.TeamId
        D = emd_matrix(X[m], emd_path(ptype), a.workers)  # the slow part: N^2 / 2 EMDs

        for model, order in ORDERS.items():
            r = noise_corrected(sequential_shares(D, d, order), d, order)
            rows += [dict(ptype=ptype, model=model, **x) for x in r]

            shares = {x["term"]: f"{100 * x['share_stable_corrected']:.0f}%" for x in r}
            noise = 1 - sum(x["share_total_corrected"] for x in r)
            print(f"{ptype}, {model}, n={len(d)}: {shares}")
            print(f"  noise: {100 * noise:.0f}% of all variation")
        del D
    TABLES_PATH.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(TABLES_PATH / "decomposition.csv", index=False)


if __name__ == "__main__":
    main()
