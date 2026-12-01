"""The figures of the abstract, as PDF in results/figures.

    python -m scripts.figures

1. fig_pipeline (Figure~\\ref{fig:pipeline}): from one tracked phase to the
   decomposition: tracking, the standardized example shape, two pairs of shapes along
   the range of distances, decomposition of the stable variation in mid-block and
   build-up (results/tables/decomposition.csv).
2. fig_clubs_marking: man share per club with 95% intervals over team-matches.
   fig_marking_instability: man share vs block spread within the match, team-matches
   in gray with a trend line, those of Heidenheim and Bayern in color, club means
   in green (instability.csv).
3. fig_coach_changes (Figure~\\ref{fig:coach-changes}): one row per club (Mainz under
   Fischer, Frankfurt under Riera); left the shape distance between its matches, right
   the man share per match.
   fig_coach_grid: the shape distance between the matches of every club that changed
   coach, on one color scale, with the shape R2 per change.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.patheffects as patheffects
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyArrowPatch
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd

from config import (
    BALL_ID,
    CACHE_PATH,
    CLUBS_FILE,
    COACH_CHANGES_FILE,
    FIGURES_PATH,
    TABLES_PATH,
)
from formations.phases import labelled_shapes, match_dates
from formations.roles import align, emd, mean_shape
from formations.tracking import (
    clock_offsets,
    compute_orientation,
    directions_by_team,
    load_match,
    phase_mean_positions,
    team_positions,
)
from scripts.coach_changes import club_matrix, team_match_means
from scripts.marking import MID

# colors: white background, dark text, green and magenta-red for the two example phases
# (green is also the main data color), gray for noise, the same red for coach changes
SURFACE, INK, INK2, GRID = "#ffffff", "#0b0b0b", "#52514e", "#e4e3df"
C = ["#32a189", "#c50050"]
NOISE, LINE_C = "#c9c8c2", C[1]
# distance heatmaps: dark green = similar, through the main green to near white
DIST_CMAP = LinearSegmentedColormap.from_list("dist", ["#1c594b", C[0], "#ebf6f3"])
# figure 1 decomposition: green for the team and its label, red for match and segment
# label and team in reds, label (the focus) the full one; match and line-up in greens
DECOMP_COLORS = {
    "label": C[1],
    "TeamId": "#e58cb0",
    "team_match": C[0],
    "seg": "#a3d5ca",
}
DECOMP_DARK = ("label", "team_match")  # white text on these fills

# figure 3: (club, incoming coach); his first match is first_match in coach_changes.csv,
# the matches between the dismissal and it were under an interim coach
CLUBS = [
    ("1. FSV Mainz 05", "Urs Fischer"),
    ("Eintracht Frankfurt", "Albert Riera"),
]
# coach grid: the clubs that changed coach, in order of the change
GRID_CLUBS = [
    "Bayer 04 Leverkusen",
    "Borussia Mönchengladbach",
    "VfL Wolfsburg",
    "FC Augsburg",
    "1. FSV Mainz 05",
    "Eintracht Frankfurt",
    "SV Werder Bremen",
    "1. FC Köln",
    "1. FC Union Berlin",
]

# figure 1: the example phase (Bayern, 12 s, 4-2-3-1), compared with the phases at these
# percentiles of its distances to all other mid-block phases
PIPELINE_EXAMPLE = "DFL-MAT-J041VG_DFL-CLU-00000G_257_39611_Mittelfeldpressing"
PAIR_PERCENTILES = (5, 95)
# figure 1 is printed at text width: all its text is scaled by this factor
PIPELINE_FONT_SCALE = 1.45

# figure 5a: label offsets (points) and alignment where the default (right) overlaps
CLUB_LABEL_OFFSETS = {
    "Köln": ((-6, 0), "right"),
    "Hamburg": ((-6, 0), "right"),
    "Stuttgart": ((-6, 0), "right"),
}

# figure 5a: clubs whose team-matches are drawn in their own color (the two extremes)
HIGHLIGHT_CLUBS = {"1. FC Heidenheim 1846": C[1], "FC Bayern München": "#2f62a8"}

# short club names for labels
SHORT = {
    "1. FC Heidenheim 1846": "Heidenheim",
    "1. FC Köln": "Köln",
    "1. FC Union Berlin": "Union Berlin",
    "1. FSV Mainz 05": "Mainz",
    "Bayer 04 Leverkusen": "Leverkusen",
    "Borussia Dortmund": "Dortmund",
    "Borussia Mönchengladbach": "Gladbach",
    "Eintracht Frankfurt": "Frankfurt",
    "FC Augsburg": "Augsburg",
    "FC Bayern München": "Bayern",
    "FC St. Pauli": "St. Pauli",
    "Hamburger SV": "Hamburg",
    "RB Leipzig": "Leipzig",
    "Sport-Club Freiburg": "Freiburg",
    "SV Werder Bremen": "Bremen",
    "TSG Hoffenheim": "Hoffenheim",
    "VfB Stuttgart": "Stuttgart",
    "VfL Wolfsburg": "Wolfsburg",
}
# paper style: Lato (Google Fonts, fonts/), white background
for font in (Path(__file__).parents[1] / "fonts").glob("*.ttf"):
    font_manager.fontManager.addfont(font)
plt.rcParams.update(
    {
        "font.family": "Lato",
        "mathtext.fontset": "custom",
        "mathtext.rm": "Lato",
        "mathtext.it": "Lato:italic",
        "mathtext.bf": "Lato:bold",
        "font.size": 9,
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "axes.edgecolor": INK2,
        "axes.labelcolor": INK,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "text.color": INK,
    }
)


def save(fig, name):
    """Save as results/figures/<name>.pdf, and as <name>.svg for the Word manuscript
    (text as paths, so it renders without the fonts)."""
    FIGURES_PATH.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "svg"):
        fig.savefig(
            FIGURES_PATH / f"{name}.{ext}",
            bbox_inches="tight",
            pad_inches=0.08,
            facecolor=SURFACE,
        )
    print(FIGURES_PATH / f"{name}.pdf")


def style(ax):
    """No top and right spines, muted ticks."""
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=INK2, labelsize=8.5)


def panel_title(ax, head, sub=None, sub_size=9):
    """Panel title in two lines: head in roman, sub in italic below it. Without a sub
    the head stays at the same height, level with the titles of the other panels."""
    ax.set_title(head, loc="left", fontsize=10.5, pad=8 + sub_size, color=INK)
    if sub:
        kw = dict(fontsize=sub_size, style="italic", color=INK2, va="bottom", ha="left")
        ax.text(0, 1.02, sub, transform=ax.transAxes, **kw)


def short(club):
    return SHORT.get(club, club)


def club_names():
    return {c["dfl_id"]: c["name"] for c in json.load(open(CLUBS_FILE))}


# -------------------------------------------------------------------------- 1. pipeline
def example_tracking(row):
    """A phase's outfield trajectories [T, 10, 2], mean positions [10, 2] and ball
    [T, 2], rotated so that the team attacks toward +x."""
    tracking = load_match(row.MatchId)
    directions = directions_by_team(compute_orientation(tracking))
    sign = directions[row.TeamId]

    # the half the phase is in
    frames = tracking.drop_duplicates("frame_n")[["section", "frame_n"]]
    offsets = clock_offsets(frames)
    section = [s for s, (f0, _) in offsets.items() if f0 <= row.StartFrame][-1]
    frame0 = offsets[section][0]
    n = int(frames[frames.section == section].frame_n.max()) - frame0 + 1

    # the ten outfield players of the phase and their trajectories
    full, person_id = team_positions(
        tracking, directions, section, frame0, n, row.TeamId
    )
    means = phase_mean_positions(full, frame0, person_id, pd.DataFrame([row]))
    ids, mean = means[row.sample_id]
    sel = [int(np.flatnonzero(person_id == i)[0]) for i in ids]
    traj = full[row.StartFrame - frame0 : row.EndFrame - frame0, sel]

    ball = tracking[(tracking.section == section) & (tracking.team_id == BALL_ID)]
    ball = ball.drop_duplicates("frame_n").set_index("frame_n")
    ball = ball.reindex(range(row.StartFrame, row.EndFrame))[["x", "y"]].to_numpy()
    return traj, mean, ball * sign[section]


def load_pipeline_data():
    """Everything figure 1 shows, computed from the tracking data and the caches."""
    phases, X = labelled_shapes(("mid-block",))
    i_ex = int(np.flatnonzero((phases.sample_id == PIPELINE_EXAMPLE).to_numpy())[0])
    row = phases.iloc[i_ex]
    traj, mean, ball = example_tracking(row)

    # number the example's role slots like its label's template, from the back line
    # forward (sorted by depth in half spread units, then by width)
    rng = np.random.default_rng(0)
    y = phases.y.to_numpy()
    same_label = rng.choice(np.flatnonzero(y == y[i_ex]), 1500, replace=False)
    tmpl = mean_shape(list(X[same_label]))[0]
    tmpl = tmpl[np.lexsort((tmpl[:, 1], np.round(tmpl[:, 0] * 2)))]
    ex = align(tmpl, X[i_ex])

    # the example against the phases at PAIR_PERCENTILES of its distances to all other
    # phases (row of the cached EMD matrix of scripts.decomposition)
    d_row = np.asarray(np.load(CACHE_PATH / "emd_midblock.npy", mmap_mode="r")[i_ex])
    rest = np.delete(np.arange(len(phases)), i_ex)
    pairs = []
    for q in PAIR_PERCENTILES:
        j = rest[np.argmin(np.abs(d_row[rest] - np.percentile(d_row[rest], q)))]
        shape = align(ex, X[j])
        pairs.append(dict(row=phases.iloc[j], shape=shape, d=emd(ex, shape), q=q))

    # team entered first, so the label's share is the part beyond the team
    decomp = pd.read_csv(TABLES_PATH / "decomposition.csv")
    decomp = decomp[decomp.model == "team first"]
    return dict(
        row=row,
        traj=traj,
        mean=mean,
        ball=ball,
        ex=ex,
        pairs=pairs,
        names=club_names(),
        decomp=decomp.set_index(["ptype", "term"]),
    )


def pitch(ax, xlim=(-52.5, 52.5), ylim=(-34, 34)):
    """Outline of a 105 x 68 m pitch: touchlines, halfway line, centre circle, boxes."""
    kw = {"fill": False, "lw": 0.8, "color": "0.55"}
    ax.add_patch(
        plt.Rectangle((xlim[0], ylim[0]), xlim[1] - xlim[0], ylim[1] - ylim[0], **kw)
    )
    ax.plot([0, 0], ylim, color="0.55", lw=0.8)
    ax.add_patch(plt.Circle((0, 0), 9.15, **kw))
    for sgn in (-1, 1):
        ax.add_patch(
            plt.Rectangle((sgn * 52.5 - (sgn > 0) * 16.5, -20.16), 16.5, 40.32, **kw)
        )
    ax.set_xlim(xlim[0] - 2, xlim[1] + 2)
    ax.set_ylim(ylim[0] - 2, ylim[1] + 2)
    ax.set_aspect("equal")
    ax.axis("off")


def attack_arrow(ax, right, bottom, unit=1.0):
    """'attack ->' inside the bottom-right corner of a pitch, below the penalty box
    (metres; right: the goal line attacked, bottom: the touchline). Panels without a
    pitch pass the size of a metre in their units as `unit`. Returns its height."""
    y = bottom + 4 * unit
    ax.annotate("", (right - 3 * unit, y), (right - 10 * unit, y), annotation_clip=False,
                arrowprops={"arrowstyle": "-|>,head_length=0.35,head_width=0.15",
                            "color": INK2, "lw": 0.6, "shrinkA": 0, "shrinkB": 0})
    ax.text(right - 11 * unit, y, "attack", ha="right", va="center", fontsize=6,
            color=INK2)
    return y


def draw_tracking(ax, data, title):
    """Panel a of figure 1: trajectories, ball and mean positions of the example."""
    traj, mean, ball = data["traj"], data["mean"], data["ball"]
    pitch(ax)
    for k in range(10):
        ax.plot(traj[:, k, 0], traj[:, k, 1], color=C[0], lw=0.7, alpha=0.35)
    ax.plot(
        ball[:, 0], ball[:, 1], color=INK2, lw=0.9, alpha=0.7, ls="--", label="Ball"
    )
    ax.scatter(
        mean[:, 0],
        mean[:, 1],
        s=55,
        color=C[0],
        edgecolor=SURFACE,
        lw=1.2,
        zorder=5,
        label="Mean position",
    )
    ax.annotate(
        "",
        xy=(53, -39),
        xytext=(44, -39),
        annotation_clip=False,
        arrowprops={"arrowstyle": "->", "color": INK2, "lw": 0.8},
    )
    ax.text(43, -39, "Attack", ha="right", va="center", fontsize=8.5, color=INK2)
    ax.legend(
        loc="lower left",
        bbox_to_anchor=(-0.03, -0.12),
        ncol=2,
        frameon=False,
        fontsize=8.5,
        columnspacing=0.5,
        handlelength=1.5,
        handletextpad=0.3,
    )
    panel_title(ax, title)



def draw_decomposition(ax, data, title):
    """Last panel of figure 1: one stacked bar per phase type, team entered before the
    label."""
    dcp = data["decomp"]
    terms = ["TeamId", "label", "team_match", "seg"]
    labels = ["Team", "Formation label (beyond team)", "Match", "Line-up segment"]
    ptypes = [("mid-block", "Mid-block"), ("build-up", "Build-up")]
    for i, (pt, pt_name) in enumerate(ptypes):
        vals = 100 * dcp.loc[pt].share_stable_corrected[terms].to_numpy()
        left = 0
        for term, lab, v in zip(terms, labels, vals):
            ax.barh(
                i,
                v,
                left=left,
                height=0.42,
                color=DECOMP_COLORS[term],
                edgecolor=SURFACE,
                lw=1.5,
                label=lab if i == 0 else None,
            )
            dark = term in DECOMP_DARK
            ax.text(
                left + v / 2,
                i,
                f"{v:.0f}",
                ha="center",
                va="center",
                fontsize=8.5,
                color=SURFACE if dark else INK,
            )
            left += v
        ax.text(
            -2,
            i - 0.26,
            f"{pt_name}",
            ha="left",
            va="bottom",
            fontsize=9.5,
            color=INK,
        )
    ax.set_xlim(-2, 101)
    ax.set_ylim(1.35, -0.5)
    ax.set_box_aspect(1 / 1.9)
    ax.axis("off")
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.2),
        ncol=2,
        frameon=False,
        fontsize=8.5,
        handlelength=1,
        columnspacing=1.2,
    )
    panel_title(ax, title)


def fit_to_first(fig, axes, panels, gap=0.03):
    """Size the panels so that each, with its legend, is as tall as axes[0] with its
    legend: plot tops level with axes[0], legend bottoms level with its legend, each
    legend `gap` below its plots. A panel is (grid of axes [rows][cols], width / height
    of a cell, owner of the legend, spacing between cells in figure height units)."""
    fig.canvas.draw()  # the equal-aspect panels shrink to their final size on drawing
    to_fig = fig.transFigure.inverted()
    renderer = fig.canvas.get_renderer()

    def extent(artist):
        return artist.get_window_extent(renderer).transformed(to_fig)

    top, bottom = axes[0].get_position().y1, extent(axes[0].get_legend()).y0
    fig_w, fig_h = fig.get_size_inches()
    for grid, aspect, owner, space in panels:
        rows, cols = len(grid), len(grid[0])
        legend = owner.get_legend()
        h = top - bottom - extent(legend).height - gap
        ch = (h - (rows - 1) * space) / rows
        cw = ch * aspect * fig_h / fig_w
        sx = space * fig_h / fig_w
        w = cols * cw + (cols - 1) * sx
        boxes = [a.get_position() for row in grid for a in row]
        cx = (min(b.x0 for b in boxes) + max(b.x1 for b in boxes)) / 2
        for r, row in enumerate(grid):
            for c, a in enumerate(row):
                x0 = cx - w / 2 + c * (cw + sx)
                y0 = top - (r + 1) * ch - r * space
                a.set_position([x0, y0, cw, ch])
        legend.set_bbox_to_anchor((cx, top - h - gap), transform=fig.transFigure)
    fig.canvas.draw()


def connect(fig, groups, y_ax):
    """Arrows in the gaps between groups of axes, at the middle height of y_ax."""
    pos = y_ax.get_position()
    y = (pos.y0 + pos.y1) / 2
    spans = [
        (min(a.get_position().x0 for a in g), max(a.get_position().x1 for a in g))
        for g in groups
    ]
    for (_, left), (right, _) in zip(spans[:-1], spans[1:]):
        gap = right - left
        fig.add_artist(
            FancyArrowPatch(
                (left + 0.2 * gap, y),
                (right - 0.2 * gap, y),
                transform=fig.transFigure,
                arrowstyle="-|>,head_length=6,head_width=3.5",
                color=INK2,
                lw=1.4,
            )
        )


def shape_axes(ax, lim=2.4):
    """Square axes for standardized shapes, without frame, with a faint cross at 0."""
    ax.set_aspect("equal")
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.axhline(0, color=GRID, lw=0.6, zorder=0)
    ax.axvline(0, color=GRID, lw=0.6, zorder=0)
    ax.axis("off")


def draw_pair(ax, ex, other, size=1.0, ex_label=None, other_label=None):
    """Two aligned shapes, the example as blue dots, the other as red squares, and an
    arrow from each slot of the example to its matched slot."""
    ax.scatter(
        ex[:, 0],
        ex[:, 1],
        s=70 * size,
        color=C[0],
        edgecolor=SURFACE,
        lw=1.2 * size,
        zorder=5,
        label=ex_label,
    )
    ax.scatter(
        other[:, 0],
        other[:, 1],
        s=60 * size,
        facecolor=SURFACE,
        edgecolor=C[1],
        lw=2 * size,
        marker="s",
        zorder=5,
        label=other_label,
    )
    arrow = {"arrowstyle": "->", "color": INK2, "lw": 0.8, "mutation_scale": 10 * size}
    for a_, b_ in zip(ex, other):
        ax.annotate("", b_, a_, arrowprops=arrow)


def draw_pipeline_figure(data, name=None):
    """Figure 1: tracking, the standardized example shape, two pairs of shapes along
    the range of distances, decomposition."""
    row, ex, names = data["row"], data["ex"], data["names"]
    fig = plt.figure(figsize=(19.5, 5))
    gs = fig.add_gridspec(1, 4, width_ratios=[1.4, 1, 2, 1.8], wspace=0.22)
    a = fig.add_subplot(gs[0])
    draw_tracking(a, data, "a) One phase of tracking")

    # b) the example's mean positions, standardized
    b = fig.add_subplot(gs[1])
    b.scatter(
        ex[:, 0],
        ex[:, 1],
        s=70,
        color=C[0],
        edgecolor=SURFACE,
        lw=1.2,
        zorder=5,
        label=f"{short(names[row.TeamId])}, label {row.formation}",
    )
    shape_axes(b)
    # scale bar: one standard deviation, the unit of both axes
    b.plot([1.1, 2.1], [-2.15, -2.15], color=INK, lw=1.2)
    b.text(1.6, -2.05, "1 SD", ha="center", va="bottom", fontsize=8.5, color=INK)
    b.legend(loc="upper center", frameon=False, fontsize=8.5)
    panel_title(b, "b) Standardized shape")

    # c) two pairs, distance increasing
    sub = gs[2].subgridspec(1, 2)
    grid = [[fig.add_subplot(sub[0, c]) for c in range(2)]]
    for ax, pair in zip(grid[0], data["pairs"]):
        draw_pair(ax, ex, pair["shape"], size=0.8)
        shape_axes(ax)
        ax.text(
            0.5,
            1.0,
            f"EMD = {pair['d']:.2f}",
            transform=ax.transAxes,
            ha="center",
            va="bottom",
            fontsize=8.5,
            color=INK,
        )
    # legend handles only: the example and a compared phase
    owner = grid[0][0]
    owner.scatter([], [], s=50, color=C[0], edgecolor=SURFACE, label="Example phase")
    owner.scatter(
        [],
        [],
        s=36,
        facecolor=SURFACE,
        edgecolor=C[1],
        lw=1.5,
        marker="s",
        label="Compared phase",
    )
    owner.legend(loc="upper center", frameon=False, fontsize=8.5, ncol=2)
    panel_title(owner, "c) Pairwise distance between all shapes")

    d = fig.add_subplot(gs[3])
    draw_decomposition(d, data, "d) Variance decomposition of shape distances")
    for t in fig.findobj(matplotlib.text.Text):
        t.set_fontsize(t.get_fontsize() * PIPELINE_FONT_SCALE)
    fit_to_first(
        fig,
        [a],
        [
            ([[b]], 1, b, 0),
            (grid, 1, owner, 0.03),
            ([[d]], 1.9, d, 0),
        ],
    )
    # dots below the pairs: the same for all other phases
    lo, hi = grid[0][0].get_position(), grid[0][1].get_position()
    fig.text(
        (lo.x0 + hi.x1) / 2,
        lo.y0,
        "...",
        ha="center",
        va="top",
        fontsize=14 * PIPELINE_FONT_SCALE,
        color=INK,
    )
    connect(fig, [[a], [b], [x for r in grid for x in r], [d]], b)
    if name:
        save(fig, name)
    return fig


# -------------------------------------------------------------------- 2. clubs, marking
def club_man_intervals(n_boot=2000, seed=0):
    """Man share per club (mid-block, phases weighted by length) with a bootstrap 95%
    interval over its team-matches; sorted from most to least man-oriented."""
    H = pd.read_parquet(MID / "phases.parquet")
    H["wm"] = H.man * H["T"]
    tm = H.groupby(["club", "MatchId"])[["wm", "T"]].sum()
    rng = np.random.default_rng(seed)
    rows = {}
    for club, g in tm.groupby(level=0):
        wm, w = g.wm.to_numpy(), g["T"].to_numpy()
        idx = rng.integers(0, len(g), (n_boot, len(g)))
        boot = wm[idx].sum(1) / w[idx].sum(1)
        rows[club] = dict(
            man=wm.sum() / w.sum(),
            lo=np.percentile(boot, 2.5),
            hi=np.percentile(boot, 97.5),
        )
    league = H.wm.sum() / H["T"].sum()
    return pd.DataFrame(rows).T.sort_values("man", ascending=False), league


def draw_clubs_figure(name=None):
    """Figure 5: man share per club with 95% intervals, in percent."""
    t, league = club_man_intervals()
    t, league = 100 * t, 100 * league

    fig, a = plt.subplots(figsize=(4.5, 3.6))

    # one row per club, most man-oriented at the top
    y = np.arange(len(t))[::-1]
    a.errorbar(
        t.man,
        y,
        xerr=[t.man - t.lo, t.hi - t.man],
        fmt="o",
        ms=4,
        color=C[0],
        ecolor=C[0],
        elinewidth=1,
        zorder=3,
    )
    a.axvline(league, color=INK2, lw=0.8, ls="--", zorder=1)
    a.annotate(
        f"League {league:.0f}%",
        (league, y.max() + 0.6),
        xytext=(3, 0),
        textcoords="offset points",
        fontsize=7.5,
        color=INK2,
    )
    a.set_yticks(y)
    a.set_yticklabels([short(c) for c in t.index], fontsize=8)
    a.set_ylim(-0.8, y.max() + 1.4)
    a.set_xlabel("Man-marking share of defender time (%)")
    a.xaxis.set_major_locator(plt.MultipleLocator(5))
    a.grid(axis="x", color=GRID, lw=0.8)
    a.set_axisbelow(True)

    style(a)
    a.tick_params(labelcolor=INK)  # same colour as the axis label

    if name:
        save(fig, name)
    return fig


def local_linear(x, y, grid, bandwidth):
    """Trend line: locally weighted linear fit of y on x (Gaussian weights) at grid."""
    out = []
    for g in grid:
        w = np.exp(-0.5 * ((x - g) / bandwidth) ** 2)
        X = np.column_stack([np.ones_like(x), x - g])
        out.append(np.linalg.lstsq(X * np.sqrt(w)[:, None], y * np.sqrt(w), rcond=None)[0][0])
    return np.array(out)


def draw_instability_figure(name=None, trend=True):
    """Figure 6: man share vs block spread within the match, every team-match in gray
    with its trend line (left out with trend=False), the team-matches of HIGHLIGHT_CLUBS
    in their color, the club means in green, the three clubs that mark least and most
    named (highlighted clubs in their color)."""
    ins = pd.read_csv(TABLES_PATH / "instability.csv")
    clubs = ins.groupby("club")[["man", "spread"]].mean().sort_values("man")

    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    # visual order: team-matches faint, the trend line above them, the clubs on top
    ax.scatter(ins.man, ins.spread, s=7, color=NOISE, alpha=0.6, linewidth=0, zorder=2)
    if trend:
        grid = np.linspace(*np.percentile(ins.man, [2, 98]), 100)
        fit = local_linear(ins.man.to_numpy(), ins.spread.to_numpy(), grid, 0.04)
        ax.plot(grid, fit, color="#8f8e88", lw=1.3, zorder=3)
    for club, color in HIGHLIGHT_CLUBS.items():
        hl = ins[ins.club == club]
        ax.scatter(hl.man, hl.spread, s=12, color=color, alpha=0.8, linewidth=0, zorder=3.5)
    ax.scatter(
        clubs.man,
        clubs.spread,
        s=30,
        marker="s",
        color=C[0],
        edgecolor=SURFACE,
        linewidth=1,
        zorder=4,
    )
    # each label right next to its square, left where the right is taken; a white halo
    # over the gray team-matches
    halo = [patheffects.withStroke(linewidth=2.5, foreground=SURFACE)]
    for club, r in pd.concat([clubs.head(3), clubs.tail(3)]).iterrows():
        dx, ha = CLUB_LABEL_OFFSETS.get(short(club), ((6, 0), "left"))
        ax.annotate(
            short(club),
            (r.man, r.spread),
            xytext=dx,
            textcoords="offset points",
            ha=ha,
            va="center",
            fontsize=8,
            color=HIGHLIGHT_CLUBS.get(club, INK),
            path_effects=halo,
            zorder=5,
        )
    ax.set_xlabel("Man-marking share")
    ax.set_ylabel("Block spread")
    style(ax)

    if name:
        save(fig, name)
    return fig


# --------------------------------------------------------------------- 3. coach changes
def match_man(g, rng, n_boot=1000):
    """Man share (man-marking) of a team-match, phases weighted by length,
    with a bootstrap 95% interval over its phases."""
    w, v = g["T"].to_numpy(float), g["man"].to_numpy()
    idx = rng.integers(0, len(g), (n_boot, len(g)))
    boot = (w[idx] * v[idx]).sum(1) / w[idx].sum(1)
    return pd.Series(
        {
            "man": np.average(v, weights=w),
            "lo": np.percentile(boot, 2.5),
            "hi": np.percentile(boot, 97.5),
            "n": len(g),
        }
    )


def distance_scale(ids, phases, means, dates, mats=None):
    """Color range of the distance heatmaps: the 2nd and 98th percentile of the
    distances between the matches of the GRID_CLUBS, the same in every coach figure."""
    if mats is None:
        mats = {c: club_matrix(ids[c], phases, means, dates) for c in GRID_CLUBS}
    off = np.concatenate([D[D > 0] for _, D in mats.values()])
    return np.percentile(off, [2, 98])


def draw_lower(ax, D, vmin, vmax):
    """Distance heatmap below the diagonal only (the matrix is symmetric)."""
    im = ax.imshow(
        np.ma.masked_where(np.triu(np.ones_like(D, bool)), D),
        cmap=DIST_CMAP,
        vmin=vmin,
        vmax=vmax,
    )
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    return im


def mark_change(ax, j, n):
    """Coach change between rows/columns j - 0.5 and j + 0.5, drawn only inside the
    lower triangle: the matches after the change against those before it."""
    ax.plot([-0.5, j], [j, j], color=LINE_C, lw=1)
    ax.plot([j, j], [j, n - 0.5], color=LINE_C, lw=1)


def draw_coach_figure(clubs=CLUBS, name=None):
    """Figure 3: one row per club; shape distance between its matches (left) and its
    man share per match (right), with the coach change marked."""
    ids = {v: k for k, v in club_names().items()}
    dates = match_dates()
    changes = pd.read_csv(COACH_CHANGES_FILE, parse_dates=["date", "first_match"])
    phases, _, means = team_match_means()
    vmin, vmax = distance_scale(ids, phases, means, dates)
    H = pd.read_parquet(MID / "phases.parquet")
    rng = np.random.default_rng(0)

    fig = plt.figure(figsize=(6.5, 2.8 * len(clubs)))
    rows = np.atleast_1d(fig.subfigures(len(clubs), 1, hspace=0.04))
    for r, (sf, (club, coach)) in enumerate(zip(rows, clubs)):
        # the old coach left on out_date, the new one took over on in_date
        ch = changes[(changes.club == club) & (changes.incoming == coach)].iloc[0]
        out_date = ch.date
        in_date = ch.first_match if pd.notna(ch.first_match) else ch.date

        # row header: letter and club name
        sf.text(
            0.005,
            0.985,
            f"{'abcdefghij'[r]}) {short(club)}",
            fontsize=10.5,
            weight="bold",
            va="top",
            color=INK,
        )
        axes = sf.subplots(1, 2, gridspec_kw={"width_ratios": [1, 1.7]})
        sf.subplots_adjust(left=0.035, right=0.95, top=0.86, bottom=0.14, wspace=0.18)

        # left: shape distance between the club's matches, in date order
        keys, D = club_matrix(ids[club], phases, means, dates)
        d = dates.loc[[k.split("_")[0] for k in keys]]
        ax = axes[0]
        draw_lower(ax, D, vmin, vmax)
        ax.set_anchor("W")  # flush left: the square leaves no gap at the margin
        mark_change(ax, int((d < in_date).sum()) - 0.5, len(D))
        # matchday of each column: the match's place among all the club's matches (a
        # match with too few mid-block phases has no column); a tick at every 5th
        played = dates.loc[H.MatchId[H.TeamId == ids[club]].unique()].sort_values()
        day = {m: i + 1 for i, m in enumerate(played.index)}
        rows_day = [day[k.split("_")[0]] for k in keys]
        ticks = [i for i, x in enumerate(rows_day) if x % 5 == 0]
        labels = [rows_day[i] for i in ticks]
        ax.set_xticks(ticks)
        ax.set_xticklabels(labels)
        ax.set_yticks(ticks)
        ax.set_yticklabels(labels)
        ax.tick_params(colors=INK2, labelsize=8.5)
        ax.set_xlabel("Matchday", fontsize=8)

        # right: man share per match (interim in gray)
        ax = axes[1]
        Hc = H[H.TeamId == ids[club]]
        M = (
            Hc.groupby("MatchId")
            .apply(match_man, rng=rng)
            .join(dates)
            .sort_values("date")
        )
        M["day"] = np.arange(1, len(M) + 1)
        pre = M[M.date.dt.normalize() <= out_date]
        interim = M[(M.date.dt.normalize() > out_date) & (M.date < in_date)]
        post = M[M.date >= in_date]

        ax.plot(M.day, M.man, color=C[0], lw=1, alpha=0.35, zorder=2)
        for g, c in ((pre, C[0]), (interim, NOISE), (post, C[0])):
            ax.errorbar(
                g.day,
                g.man,
                yerr=[g.man - g.lo, g.hi - g.man],
                fmt="o",
                ms=2.5,
                color=c,
                ecolor=c,
                elinewidth=0.7,
                zorder=3,
            )
        ax.axvline(post.day.min() - 0.5, color=LINE_C, lw=1, zorder=1)
        if len(interim):
            ax.axvline(interim.day.min() - 0.5, color=INK2, lw=0.8, ls=":", zorder=1)
        ax.set_ylim(0.1, 0.65)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{100 * y:.0f}"))
        ax.set_xlim(0, len(M) + 1)
        ax.set_xticks(range(5, len(M) + 1, 5))
        ax.set_xlabel("Matchday", fontsize=8)
        ax.set_ylabel("Man-marking share (%)", fontsize=8)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        style(ax)

    if name:
        save(fig, name)
    return fig


def draw_coach_grid(clubs=GRID_CLUBS, name=None):
    """Shape distance between the matches of every club that changed coach, on one
    color scale; red lines at the new coaches' first matches, the shape R2 of each
    change (coach_changes.csv) behind the club name."""
    ids = {v: k for k, v in club_names().items()}
    dates = match_dates()
    changes = pd.read_csv(COACH_CHANGES_FILE, parse_dates=["date", "first_match"])
    res = pd.read_csv(TABLES_PATH / "coach_changes.csv")
    phases, _, means = team_match_means()
    mats = {c: club_matrix(ids[c], phases, means, dates) for c in clubs}
    vmin, vmax = distance_scale(ids, phases, means, dates, mats)

    rows = -(-len(clubs) // 3)
    fig, axes = plt.subplots(rows, 3, figsize=(6.5, 2.1 * rows + 0.5))
    for i, (ax, club) in enumerate(zip(axes.flat, clubs)):
        keys, D = mats[club]
        d = dates.loc[[k.split("_")[0] for k in keys]]
        im = draw_lower(ax, D, vmin, vmax)
        r2 = []
        for ch in changes[changes.club == club].itertuples():
            first = ch.first_match if pd.notna(ch.first_match) else ch.date
            mark_change(ax, int((d < first).sum()) - 0.5, len(D))
            r = res[(res.club == club) & res.change.str.endswith(ch.incoming)].iloc[0]
            if pd.notna(r.R2_shape):
                r2.append(f"{r.R2_shape:.2f}")
        head = f"{'abcdefghijkl'[i]}) {short(club)}"
        if r2:
            head += f" ($R^2$ = {', '.join(r2)})"
        ax.set_title(head, loc="left", fontsize=9.5, pad=4, color=INK)
        ax.set_xticks([])
        ax.set_yticks([])
        if i // 3 == rows - 1:
            ax.set_xlabel("Matchday 1–34", fontsize=7.5, color=INK2)
        if i % 3 == 0:
            ax.set_ylabel("Matchday 1–34", fontsize=7.5, color=INK2)
    for ax in axes.flat[len(clubs) :]:
        ax.axis("off")
    fig.subplots_adjust(left=0.05, right=0.98, top=0.96, bottom=0.13, hspace=0.18, wspace=0.15)
    cax = fig.add_axes([0.3, 0.05, 0.4, 0.012])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.set_label(
        "Shape distance between matches (EMD); darker = more similar",
        fontsize=7,
        color=INK2,
    )
    cb.ax.tick_params(labelsize=6.5, colors=INK2)
    if name:
        save(fig, name)
    return fig


if __name__ == "__main__":
    draw_pipeline_figure(load_pipeline_data(), name="fig_pipeline")
    draw_clubs_figure(name="fig_clubs_marking")
    draw_instability_figure(name="fig_marking_instability")
    draw_instability_figure(name="fig_marking_instability_notrend", trend=False)
    draw_coach_figure(name="fig_coach_changes")
    draw_coach_grid(name="fig_coach_grid")
