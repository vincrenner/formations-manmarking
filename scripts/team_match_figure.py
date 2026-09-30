"""One team in one match in one picture: its high, mid and low block on the pitch, the
opponents' shape and the man-marking links between them, and the man-marking share.

    python -m scripts.team_match_figure [--match DFL-MAT-J0422F] [--club "FC Bayern München"]

Mean position of every role over the team's phases of the block in the match, in pitch
coordinates (metres, the team defends the left goal). The phase means of each side are
assigned to the slots of their mean shape (Hungarian, as in formations.roles), so the
picture does not depend on who stood where or on substitutions; positions and links are
averaged per slot, weighted by phase length. A line between a defender slot and an
opponent slot for every pair with at least MIN_LINK of the defender's time marking that
opponent (HMM posterior, summed over phases), width by share, like a passing map.

The bar under each pitch is the team's share of defender-time in the man-marking state
(HMM, all phases of the block). Phases with a goalkeeper among the ten tracked players (0.15% of the phases)
are skipped.

Writes results/figures/team_match_<match>.pdf.
"""

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from mplsoccer import Pitch

from config import CLUBS_FILE
from formations.marking_hmm import MarkingHMM, load_features
from formations.phases import load_phases
from formations.roles import assignment, mean_shape
from scripts.figures import C, GRID, INK, panel_title, save
from scripts.marking import BLOCKS, MODEL

MIN_LINK = 0.05  # of the defender's time (summed over phases), for a link to be drawn
LINK_PT = 35  # link width [pt] per unit share of the defender's time
PITCH = (105, 68)  # DFL pitch [m]; the tracking origin is the centre spot
GRASS, STRIPE, LINES, OPP = "#2f6b3a", "#347240", "#f2f2f2", "#e8555a"


BLOCKS_SHOWN = (("high", "High block"), ("mid", "Mid-block"), ("low", "Low block"))


def collect(match_id, club_id, block):
    """Per-phase arrays of the team's phases of a block in the match: frames T, mean
    positions of the defenders D and the opponents O [10, 2] (pitch metres, own goal
    at -x), the posterior link matrix [defender, attacker] (frame sums) and the man
    frames summed over the ten defenders. Zonal slots are estimated per phase with the
    frozen parameters, as in scripts.marking."""
    phases = load_phases()
    mine = phases[
        (phases.MatchId == match_id) & (phases.TeamId == club_id) & (phases.block == block)
    ]
    idx, feats = load_features(BLOCKS)
    rows = np.flatnonzero(idx.sample_id.isin(mine.sample_id).to_numpy())
    model = MarkingHMM()
    model.load(MODEL, slots=False)
    model.anchor = np.load(BLOCKS / "habit_slots.npy")
    model.slots = np.zeros((len(idx), 10, 2))
    out = []
    for batch in MarkingHMM.batches(idx, rows, max_frames=50_000):
        model.update_slots(feats, idx, batch, model.slots)
        gamma = model.posteriors(feats, idx, batch)[0]
        for i, p in enumerate(batch):
            o, T = idx.offset.iat[p], idx["T"].iat[p]
            D = np.asarray(feats["D"][o : o + T], dtype=float)
            O = np.asarray(feats["O"][o : o + T], dtype=float)
            # a goalkeeper among the ten tracked players is 40 m behind the block
            c = D.mean(axis=1, keepdims=True)
            if min(np.median((X - c)[..., 0].min(1)) for X in (D, O)) < -25:
                continue
            link = gamma[i * 10 : (i + 1) * 10, :T, :10].sum(1)
            out.append(dict(T=T, D=D.mean(0), O=O.mean(0), link=link, man=link.sum()))
    return out


def aggregate(ph):
    """Role-aligned averages over the phases: dpos, opos [10, 2] and the link matrix
    [defender slot, opponent slot] (share of the defender's time)."""
    w = np.array([p["T"] for p in ph], float)
    w = w / w.sum()
    refs = {k: mean_shape([p[k] for p in ph])[0] for k in ("D", "O")}
    dpos, opos, link = 0, 0, 0
    for wi, p in zip(w, ph):
        pd_, po = assignment(refs["D"], p["D"]), assignment(refs["O"], p["O"])
        dpos, opos = dpos + wi * p["D"][pd_], opos + wi * p["O"][po]
        link = link + wi * p["link"][pd_][:, po] / p["T"]
    return dpos, opos, link


def draw(ax, pitch, ph):
    dpos, opos, link = aggregate(ph)
    shift = np.array(PITCH) / 2  # mplsoccer's custom pitch starts in the corner
    dpos, opos = dpos + shift, opos + shift

    # links: defender -> marked opponent, width by share
    for d, a in zip(*np.nonzero(link >= MIN_LINK)):
        pitch.lines(*dpos[d], *opos[a], lw=LINK_PT * link[d, a], color=LINES, alpha=0.85,
                    capstyle="butt", zorder=2, ax=ax)
    pitch.scatter(*opos.T, s=110, color=OPP, edgecolor="white", lw=1.0, zorder=3, ax=ax)
    pitch.scatter(*dpos.T, s=200, color=C[0], edgecolor="white", lw=1.2, zorder=4, ax=ax)


def share_bar(ax, share):
    """Man-marking share as a bar on a 0-100% track."""
    ax.barh(0, 1, color=GRID, height=0.6)
    ax.barh(0, share, color=C[0], height=0.6)
    ax.text(min(share, 0.85) + 0.02 if share < 0.85 else share - 0.02, 0, f"{share:.0%}",
            va="center", ha="left" if share < 0.85 else "right", fontsize=9,
            color=INK if share < 0.85 else "white")
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.5, 0.5)
    ax.axis("off")


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--match", default="DFL-MAT-J0422F")
    a.add_argument("--club", default="FC Bayern München")
    a = a.parse_args()
    clubs = {c["name"]: c["dfl_id"] for c in json.load(open(CLUBS_FILE))}

    pitch = Pitch(pitch_type="custom", pitch_length=PITCH[0], pitch_width=PITCH[1],
                  pitch_color=GRASS, line_color=LINES, stripe=True, stripe_color=STRIPE,
                  linewidth=1.2, goal_type="box")
    fig = plt.figure(figsize=(16, 4.6))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 0.07], hspace=0.06, wspace=0.05)
    for k, (block, name) in enumerate(BLOCKS_SHOWN):
        ph = collect(a.match, clubs[a.club], block)
        ax = fig.add_subplot(gs[0, k])
        pitch.draw(ax=ax)
        draw(ax, pitch, ph)
        panel_title(ax, f"{'abc'[k]}) {name}",
                    f"{len(ph)} phases, {sum(p['T'] for p in ph) / 5 / 60:.0f} min")
        share_bar(fig.add_subplot(gs[1, k]), sum(p["man"] for p in ph) / (10 * sum(p["T"] for p in ph)))
    save(fig, f"team_match_{a.match[-5:]}")


if __name__ == "__main__":
    main()
