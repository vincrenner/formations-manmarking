"""From tracking to the shape representation, for one mid-block phase: a) the players'
and the ball's tracks, b) the players' mean positions, with the centroid and one
standard deviation per axis, c) the standardized shape (centred, unit standard deviation
per axis, formations.roles.normalize).

    python -m scripts.shape_figure [--phase SAMPLE_ID] [--candidates N [--side M]]

The default phase is a mid-block phase whose block is off-centre, toward one flank, and
much wider than deep, so that both centring and the per-axis scaling are visible.
--candidates N draws the N most suitable phases instead (fig_shape_candidate_<i>.pdf),
to choose a new default from.

Writes results/figures/fig_shape.pdf.
"""

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from formations.phases import labelled_shapes, phase_means
from formations.roles import emd, mean_shape, normalize
from scripts.figures import (
    C,
    INK,
    INK2,
    SURFACE,
    attack_arrow,
    club_names,
    example_tracking,
    pitch,
    save,
    shape_axes,
    short,
)

EXAMPLE = "DFL-MAT-J0420X_DFL-CLU-000003_306_78850_Mittelfeldpressing"  # Wolfsburg, 12 s, ball on one side
MIN_SECONDS, MAX_SECONDS = 10, 25  # long enough for tracks, short enough to read them


def candidates(n, side=0.0):
    """Sample ids of n clear examples: among the mid-block phases with a flat block (width
    over depth spread in the top tenth, top quarter with `side`), a centroid at least
    12 m from the halfway line and at least `side` m from the pitch's long axis, those
    closest to their label's template."""
    phases, X = labelled_shapes(("mid-block",))
    means = phase_means()
    P = np.stack([means[s] for s in phases.sample_id])
    ratio = P[..., 1].std(axis=1) / P[..., 0].std(axis=1)
    ok = np.flatnonzero(
        phases.seconds.between(MIN_SECONDS, MAX_SECONDS).to_numpy()
        & (np.abs(P[..., 0].mean(axis=1)) >= 12)
        & (np.abs(P[..., 1].mean(axis=1)) >= side)
        & (ratio >= np.quantile(ratio, 0.75 if side else 0.9))
    )
    y = phases.y.to_numpy()
    templates = {c: mean_shape(list(X[y == c]))[0] for c in np.unique(y)}
    d = np.array([emd(templates[y[i]], X[i]) for i in ok])
    return list(phases.sample_id.iloc[ok[np.argsort(d)[:n]]])


def sd_box(ax, centre, sd, **kw):
    """Dashed rectangle of +-1 standard deviation per axis around centre."""
    ax.add_patch(
        plt.Rectangle(
            centre - sd,
            *(2 * sd),
            fill=False,
            ls="--",
            lw=0.8,
            color=INK2,
            zorder=3,
            **kw,
        )
    )


def head(ax, text):
    """Panel title without a subtitle (the details are in the caption)."""
    ax.set_title(text, loc="left", fontsize=10.5, pad=6, color=INK)


def draw_shape_figure(sample_id, name=None):
    phases, _ = labelled_shapes(("mid-block",))
    row = phases[phases.sample_id == sample_id].iloc[0]
    traj, mean, ball = example_tracking(row)
    centre, sd = mean.mean(axis=0), mean.std(axis=0)
    shape = normalize(mean)

    fig = plt.figure(figsize=(7.2, 1.95))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.55, 1.55, 1.2], wspace=0.2)
    a, b, c = (fig.add_subplot(gs[i]) for i in range(3))
    dot = dict(s=22, color=C[0], edgecolor=SURFACE, lw=0.7, zorder=5)

    # a) tracks
    pitch(a)
    for k in range(10):
        a.plot(traj[:, k, 0], traj[:, k, 1], color=C[0], lw=0.6, alpha=0.5)
    a.plot(*ball.T, color=INK2, lw=0.7, alpha=0.8, ls="--")
    a.plot([], [], color=C[0], lw=0.8, label="Players")
    a.plot([], [], color=INK2, lw=0.8, ls="--", label="Ball")
    # on one line with the attack arrow, mirrored into the bottom-left corner
    y = attack_arrow(a, 52.5, -34)
    a.legend(
        loc="center left",
        bbox_to_anchor=(-52.5 + 2, y),
        bbox_transform=a.transData,
        borderaxespad=0,
        borderpad=0,
        ncol=2,
        frameon=False,
        fontsize=6,
        handlelength=1.2,
        columnspacing=0.6,
        handletextpad=0.4,
    )
    print(f"{short(club_names()[row.TeamId])}, mid block, {row.seconds:.0f} s")  # for the caption
    head(a, "a) Tracking")

    # b) mean positions, centroid and +-1 SD per axis
    pitch(b)
    b.scatter(*mean.T, **dot)
    b.scatter(*centre, marker="+", s=40, color=INK, lw=1.0, zorder=6)
    sd_box(b, centre, sd)
    head(b, "b) Mean positions")

    # c) standardized: centroid at 0, unit SD per axis
    shape_axes(c, lim=2.4)
    c.scatter(*shape.T, **dot)
    sd_box(c, np.zeros(2), np.ones(2))
    # same height as the pitch panels (aspect 109 / 72 at width 1.55), so titles line up
    c.set_xlim(-2.6, 2.6)
    c.set_ylim(-2.22, 2.22)
    head(c, "c) Standardized shape")

    if name:
        save(fig, name)
    return fig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default=EXAMPLE)
    ap.add_argument("--candidates", type=int, default=0)
    ap.add_argument("--side", type=float, default=0.0, help="min. lateral offset [m]")
    args = ap.parse_args()
    if args.candidates:
        for i, s in enumerate(candidates(args.candidates, args.side)):
            print(i, s)
            draw_shape_figure(s, name=f"fig_shape_candidate_{i}")
        return
    draw_shape_figure(args.phase or candidates(1)[0], name="fig_shape")


if __name__ == "__main__":
    main()
