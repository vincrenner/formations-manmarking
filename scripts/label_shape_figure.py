"""The label on the team sheet against the shapes on the pitch: 1) what we expect, the
league's mean mid-block shape of a label, and 2) what we see, three single mid-block
phases of one team, all with that label, the same eleven and the same match.

    python -m scripts.label_shape_figure [--match DFL-MAT-J041YG] [--club "FC Bayern München"]

Size-normalized shapes as in the main pipeline (formations.phases.labelled_shapes).
The templates are the role-aligned mean shapes of all mid-block phases of each label,
over the whole league. The phases come from the team's line-up segment with the most
mid-block phases in the match (phases of at least MIN_SECONDS). The figure shows the
problem, so it picks the clearest cases: among the phases whose closest label is not the
own one, per other label the phase closest to it; the three closest fits, each to a
different label, in time order. Each phase's players
are assigned to the slots of the label it looks like and joined by that label's lines;
the title names it. The shapes are drawn on the pitch at the league's median mid-block
centroid and spread, so only the arrangement differs between the panels, not the size or
position; all four are enlarged by one factor, aspect kept, so that the widest fills
FILL of the pitch width. The default match is Bayern v Leipzig, 17 Jan 2026,
one of Bayern's mean shapes closest to 4-2-3-1 (rank 30 of 34).

Writes results/figures/<--name>.pdf and .svg (default fig_label_shape).
"""

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from mplsoccer import Pitch

from formations.phases import F, labelled_shapes, match_dates, match_offsets, raw_shapes
from formations.roles import align, emd, mean_shape
from formations.tracking import frame_clock
from scripts.figures import C, INK, SURFACE, attack_arrow, club_names, save, short

MIN_SECONDS = 12  # shorter phases are left out (a third of within-line-up variation)
PITCH = "#b8b7b2"  # pitch lines, behind the shapes
FILL = 0.9  # share of the pitch width the widest shape spans


def pick(S, templates, label, start, k=3):
    """Indices of k phases whose closest label is not the own one, each closest to a
    different label, the k closest fits; in time order (start: start frames)."""
    best = {}
    for i, s in enumerate(S):
        d = {lab: emd(t, s) for lab, t in templates.items()}
        near = min(d, key=d.get)
        if near != label and d[near] < best.get(near, (np.inf, None))[0]:
            best[near] = (d[near], i)
    chosen = [i for _, i in sorted(best.values())[:k]]
    return sorted(chosen, key=lambda i: start[i])


def title(ax, text, points, **kw):
    """Text left-aligned on the axes' top edge, `points` above it."""
    return ax.annotate(text, (0, 1), xycoords="axes fraction", xytext=(0, points),
                       textcoords="offset points", ha="left", va="bottom", **kw)


def mmss(seconds):
    """Match clock as mm:ss (first-half stoppage time runs on past 45:00)."""
    m, sec = divmod(int(seconds), 60)
    return f"{m:02d}:{sec:02d}"


def phases_of(match_id, club_id):
    """(label, templates {label: [10, 2]} of all eight labels, the phases' rows, their
    shapes [N, 10, 2], opponent id, league median mid-block centroid and spread [2]
    in metres)."""
    phases, X = labelled_shapes(("mid-block",))
    mine = phases[(phases.MatchId == match_id) & (phases.TeamId == club_id)]
    seg = mine.seg.value_counts().idxmax()
    mine = mine[(mine.seg == seg) & (mine.seconds >= MIN_SECONDS)]
    y = int(mine.y.mode().iat[0])
    templates = {F[c]: mean_shape(list(X[phases.y == c]))[0] for c in range(len(F))}
    opp = phases[(phases.MatchId == match_id) & (phases.TeamId != club_id)].TeamId.iat[0]
    centre, spread = league_block(phases)
    return F[y], templates, mine, X[mine.index], opp, centre, spread


def league_block(phases):
    """Median centroid and spread [2] (metres) of the given phases' mean positions."""
    R = raw_shapes(phases)
    return np.median(np.nanmean(R, axis=1), axis=0), np.median(np.nanstd(R, axis=1), axis=0)


def fill_zoom(shapes, spread):
    """One zoom for all shapes, so that the widest spans FILL of the pitch width."""
    return FILL * 68 / max(np.ptp(s[:, 1]) * spread[1] for s in shapes)


def draw_pitch(ax):
    """A full 105 x 68 m pitch, origin at the bottom-left corner."""
    Pitch(pitch_type="custom", pitch_length=105, pitch_width=68, line_color=PITCH,
          linewidth=0.6, line_zorder=0, pad_left=1, pad_right=1, pad_top=1,
          pad_bottom=1).draw(ax=ax)


def metres(s, centre, spread, zoom=1.0):
    """A size-normalized shape [10, 2] on the pitch, at the league's median mid-block
    centroid and spread, enlarged by `zoom` about the centroid."""
    return s * spread * zoom + centre + (52.5, 34)


def lines(t, label):
    """Slot indices of each line of the label (4-2-3-1: the deepest four, the next
    two, ...), ordered across the pitch."""
    order = np.argsort(t[:, 0])
    k, out = 0, []
    for n in map(int, label.split(" ")[0].split("-")):
        line = order[k : k + n]
        out.append(line[np.argsort(t[line, 1])])
        k += n
    return out


def draw_template(ax, t, label, m=lambda s: s):
    """The template (red squares) joined by its lines; m: to pitch metres (default: as given)."""
    xy = m(t)
    for line in lines(t, label):
        ax.plot(*xy[line].T, color=C[1], lw=0.7, alpha=0.5, zorder=2)
    ax.scatter(*xy.T, s=9, facecolor=SURFACE, edgecolor=C[1], lw=0.9, marker="s", zorder=4)


def draw_phase(ax, t, shape, label, m=lambda s: s):
    """A phase (blue dots), its players joined by the lines of the label whose
    template slots they are assigned to."""
    shape = m(align(t, shape))
    for line in lines(t, label):
        ax.plot(*shape[line].T, color=C[0], lw=0.8, zorder=4)
    ax.scatter(*shape.T, s=20, color=C[0], edgecolor=SURFACE, lw=0.4, zorder=5)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--match", default="DFL-MAT-J041YG")
    a.add_argument("--club", default="FC Bayern München")
    a.add_argument("--name", default="fig_label_shape")
    a = a.parse_args()
    names = club_names()
    club_id = {v: k for k, v in names.items()}[a.club]

    label, templates, rows, S, opp, centre, spread = phases_of(a.match, club_id)
    t = templates[label]
    d = np.array([emd(t, s) for s in S])
    D = np.array([[emd(s, r) for r in S] for s in S])
    chosen = pick(S, templates, label, rows.StartFrame.to_numpy())
    offsets = match_offsets()[a.match]
    start = frame_clock(rows.StartFrame.to_numpy(), offsets)
    end = frame_clock(rows.EndFrame.to_numpy(), offsets)
    print(f"{len(S)} phases, EMD to {label}: median {np.median(d):.2f}, "
          f"range {d.min():.2f}-{d.max():.2f}; between phases median "
          f"{np.median(D[np.triu_indices(len(S), 1)]):.2f}")

    date = match_dates()[a.match].strftime("%-d %b %Y")
    half = "first half" if "firstHalf" in rows.seg.iat[0] else "second half"
    print(f"{short(a.club)} v {short(names[opp])}, {date}, {half}")
    fig = plt.figure(figsize=(8.5, 2.0))  # scaled to the text width in Word
    gs = fig.add_gridspec(1, 5, width_ratios=[1, 0.12, 1, 1, 1], wspace=0.06)
    axes = [fig.add_subplot(gs[0, k]) for k in (0, 2, 3, 4)]
    near = {i: min(templates, key=lambda lab: emd(templates[lab], S[i])) for i in chosen}
    shown = [t] + [align(templates[near[i]], S[i]) for i in chosen]
    zoom = fill_zoom(shown, spread)
    m = lambda s: metres(s, centre, spread, zoom)
    for ax in axes:
        draw_pitch(ax)
    attack_arrow(axes[0], 105, 0)
    draw_template(axes[0], t, label, m)
    for k, i in enumerate(chosen, start=1):
        dk = {lab: emd(tk, S[i]) for lab, tk in templates.items()}
        near = min(dk, key=dk.get)
        draw_phase(axes[k], templates[near], S[i], near, m)
        name = near.replace("(", "").replace(")", "")  # "4-4-2 (flat)" -> "4-4-2 flat"
        # the match clock goes in the caption (printed below)
        title(axes[k], f"{'abc'[k - 1]}) {name}", 1, fontsize=8.5, color=INK)
        print(f"{'abc'[k - 1]}) {mmss(start[i])}-{mmss(end[i])}, {rows.seconds.iat[i]:.0f} s, "
              f"EMD {dk[near]:.2f} to {near}, {d[i]:.2f} to {label}")
    head = dict(fontsize=9.5, weight="bold", color=INK)
    title(axes[0], "What we expect (label):", 14, **head)
    title(axes[0], label, 1, fontsize=8.5, color=INK)
    title(axes[1], "What we see (shape):", 14, **head)
    save(fig, a.name)


if __name__ == "__main__":
    main()
