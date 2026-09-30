"""The figures of the abstract, as PDF in results/figures.

    python -m scripts.figures

1. fig_pipeline (Figure~\\ref{fig:pipeline}): from one tracked phase to the
   decomposition: tracking, standardized mean position, distance between two phases,
   distance matrix (40 phases per club), mid-block decomposition of the stable variation
   (results/tables/decomposition.csv).
2. fig_clubs_marking (Figure~\\ref{fig:clubs-marking}): (a) club man share vs distance
   to the own label template (clubs.csv), (b) block spread within the match by man-share
   quartile of team-matches (instability.csv).
3. fig_coach_changes (Figure~\\ref{fig:coach-changes}): one row per club (Mainz under
   Fischer, Frankfurt under Riera); left the shape distance between its matches, right
   the man share per match.
"""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import BALL_ID, CLUBS_FILE, COACH_CHANGES_FILE, FIGURES_PATH, TABLES_PATH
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

# colors: white background, dark text, four categorical colors, gray for noise,
# red for coach changes
SURFACE, INK, INK2, GRID = "#ffffff", "#0b0b0b", "#52514e", "#e4e3df"
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
NOISE, LINE_C = "#c9c8c2", "#c2410c"

# figure 3: (club, incoming coach, date he took office if later than the dismissal
# in coach_changes.csv; the matches in between were under an interim coach)
CLUBS = [
    ("1. FSV Mainz 05", "Urs Fischer", None),
    ("Eintracht Frankfurt", "Albert Riera", "2026-02-02"),
]

# figure 1: the example phase (Bayern, 34 s, 4-2-3-1) and the one it is compared with
# (Heidenheim, 34 s, 5-2-2-1)
PIPELINE_EXAMPLE = "DFL-MAT-J041VG_DFL-CLU-00000G_257_39611_Mittelfeldpressing"
PIPELINE_OTHER = "DFL-MAT-J041UE_DFL-CLU-000018_33_33740_Mittelfeldpressing"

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
# paper style: serif font, white background
plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": [
            "Times New Roman",
            "Liberation Serif",
            "Nimbus Roman",
            "STIXGeneral",
        ],
        "mathtext.fontset": "stix",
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
    """Save as results/figures/<name>.pdf."""
    FIGURES_PATH.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        FIGURES_PATH / f"{name}.pdf",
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


def panel_title(ax, head, sub):
    """Panel title in two lines: head in roman, sub in italic below it."""
    ax.set_title(head, loc="left", fontsize=10.5, pad=17, color=INK)
    kw = dict(fontsize=9, style="italic", color=INK2, va="bottom", ha="left")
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


def load_pipeline_data(per_club=40):
    """Everything figure 1 shows, computed from the tracking data and the caches."""
    phases, X = labelled_shapes(("mid-block",))
    i_ex = int(np.flatnonzero((phases.sample_id == PIPELINE_EXAMPLE).to_numpy())[0])
    i_ot = int(np.flatnonzero((phases.sample_id == PIPELINE_OTHER).to_numpy())[0])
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
    other = align(ex, X[i_ot])

    # distance matrix of a sample of phases, per_club per club, sorted by club and label
    sub = (
        phases.groupby("TeamId", group_keys=False)
        .apply(lambda g: g.sample(per_club, random_state=1))
        .sort_values(["TeamId", "y"])
    )
    S = X[sub.index.to_numpy()]
    D = np.zeros((len(S), len(S)))
    for a in range(len(S)):
        for b in range(a + 1, len(S)):
            D[a, b] = D[b, a] = emd(S[a], S[b])

    decomp = pd.read_csv(TABLES_PATH / "decomposition.csv")
    decomp = decomp[(decomp.ptype == "mid-block") & (decomp.model == "label first")]
    return dict(
        row=row,
        traj=traj,
        mean=mean,
        ball=ball,
        ex=ex,
        other=other,
        d_ex=emd(ex, other),
        other_row=phases.iloc[i_ot],
        n_phases=len(phases),
        per_club=per_club,
        D=D,
        teams=sub.TeamId.to_numpy(),
        names=club_names(),
        decomp=decomp.set_index("term"),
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


def draw_pipeline_figure(data, name=None):
    """Figure 1: from one tracked phase to the decomposition, five panels."""
    row, traj, mean, ball, ex, other = (
        data[k] for k in ("row", "traj", "mean", "ball", "ex", "other")
    )
    names = data["names"]
    fig, axes = plt.subplots(
        1,
        5,
        figsize=(19, 4.4),
        gridspec_kw={"width_ratios": [1.55, 1, 1, 1.1, 1.05], "wspace": 0.3},
    )

    # a) tracking
    ax = axes[0]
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
        xy=(52, -39),
        xytext=(32, -39),
        annotation_clip=False,
        arrowprops={"arrowstyle": "->", "color": INK2, "lw": 0.8},
    )
    ax.text(31, -39, "Attack", ha="right", va="center", fontsize=8.5, color=INK2)
    ax.legend(
        loc="lower left", bbox_to_anchor=(0, -0.12), ncol=2, frameon=False, fontsize=8.5
    )
    panel_title(
        ax,
        "a) One phase of tracking",
        f"{names[row.TeamId]}, mid-block, {row.seconds:.0f} s, label {row.formation}",
    )

    # b) standardized mean position
    ax = axes[1]
    ax.scatter(
        ex[:, 0], ex[:, 1], s=70, color=C[0], edgecolor=SURFACE, lw=1.2, zorder=5
    )
    for k, pt in enumerate(ex):
        ax.annotate(
            str(k + 1), pt, (5, 4), textcoords="offset points", fontsize=8.5, color=INK2
        )
    panel_title(
        ax,
        "b) Mean position, standardized",
        "Role slots; centred, scaled by x and y spread",
    )

    # c) two phases
    ax = axes[2]
    o = data["other_row"]
    ax.scatter(
        ex[:, 0],
        ex[:, 1],
        s=70,
        color=C[0],
        edgecolor=SURFACE,
        lw=1.2,
        zorder=5,
        label=f"{short(names[row.TeamId])}, label {row.formation}",
    )
    ax.scatter(
        other[:, 0],
        other[:, 1],
        s=60,
        facecolor=SURFACE,
        edgecolor=C[1],
        lw=2,
        marker="s",
        zorder=5,
        label=f"{short(names[o.TeamId])}, label {o.formation}",
    )
    for a_, b_ in zip(ex, other):
        ax.annotate(
            "", b_, a_, arrowprops={"arrowstyle": "->", "color": INK2, "lw": 0.8}
        )
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.2),
        frameon=False,
        fontsize=8.5,
        ncol=1,
    )
    panel_title(
        ax,
        "c) Distance between two phases",
        f"Mean matched move (EMD) = {data['d_ex']:.2f}",
    )
    for ax in axes[1:3]:
        ax.set_aspect("equal")
        ax.set_xlim(-2.4, 2.4)
        ax.set_ylim(-2.4, 2.4)
        ax.axhline(0, color=GRID, lw=0.6, zorder=0)
        ax.axvline(0, color=GRID, lw=0.6, zorder=0)
        ax.set_xlabel("Spread units")
        style(ax)
    axes[1].set_ylabel("Spread units")
    axes[2].set_yticklabels([])

    # d) matrix
    ax = axes[3]
    D, teams = data["D"], data["teams"]
    im = ax.imshow(
        D,
        cmap="Blues_r",
        vmin=np.percentile(D[D > 0], 2),
        vmax=np.percentile(D[D > 0], 98),
    )
    bounds = np.flatnonzero(teams[1:] != teams[:-1]) + 1
    for bnd in bounds:
        ax.axhline(bnd - 0.5, color=SURFACE, lw=0.4)
        ax.axvline(bnd - 0.5, color=SURFACE, lw=0.4)
    centres = [(a + b) / 2 for a, b in zip(np.r_[0, bounds], np.r_[bounds, len(teams)])]
    ax.set_xticks(centres)
    ax.set_xticklabels(
        [short(names[t]) for t in pd.unique(teams)], rotation=90, fontsize=7
    )
    ax.set_yticks([])
    ax.tick_params(length=0, colors=INK2)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    cb.set_label("EMD (spread units)", fontsize=8.5)
    cb.ax.tick_params(labelsize=8, colors=INK2)
    cb.outline.set_visible(False)
    panel_title(
        ax,
        "d) Distance between all phases",
        f"{data['n_phases']:,} phases; {data['per_club']} per club shown, "
        "sorted by club",
    )

    # e) decomposition donut
    ax = axes[4]
    dcp = data["decomp"]
    terms = ["label", "TeamId", "team_match", "seg"]
    vals = list(100 * dcp.share_stable_corrected[terms])
    noise = 100 * (1 - dcp.share_total_corrected[terms].sum())
    labels = ["Formation label", "Team (beyond label)", "Match", "Line-up segment"]
    wedges, _ = ax.pie(
        vals,
        colors=C,
        startangle=90,
        counterclock=False,
        wedgeprops={"width": 0.38, "edgecolor": SURFACE, "linewidth": 2},
    )
    ax.text(
        0,
        0,
        f"Stable part\n({noise:.0f}% of all\nvariation is\nphase noise)",
        ha="center",
        va="center",
        fontsize=8.5,
        color=INK,
    )
    ax.legend(
        wedges,
        [f"{lab} ({v:.0f}%)" for lab, v in zip(labels, vals)],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.02),
        ncol=2,
        frameon=False,
        fontsize=8.5,
        handlelength=1,
        columnspacing=1,
    )
    ax.set_aspect("equal")
    panel_title(
        ax,
        "e) What explains the mid-block",
        "Noise-corrected share of the stable variation",
    )
    if name:
        save(fig, name)
    return fig


# -------------------------------------------------------------------- 2. clubs, marking
def draw_clubs_figure(name=None):
    """Figure 2: (a) man-marking vs distance to the label per club, (b) block spread by
    man-marking quartile of team-matches."""
    t = pd.read_csv(TABLES_PATH / "clubs.csv")
    ins = pd.read_csv(TABLES_PATH / "instability.csv")
    quartile = pd.qcut(ins.man, 4, labels=["Q1\n(least)", "Q2", "Q3", "Q4\n(most)"])
    q = ins.groupby(quartile, observed=True)[["man", "spread"]].mean()

    fig, (a, b) = plt.subplots(
        1, 2, figsize=(9, 3.4), gridspec_kw={"width_ratios": [1.4, 1], "wspace": 0.55}
    )

    # a) one point per club, the three most and the two least man-oriented named
    a.scatter(
        t.man, t.d_label, s=40, color=C[0], edgecolor=SURFACE, linewidth=1.5, zorder=3
    )
    offsets = {
        "FC Bayern München": (-36, 3),
        "VfB Stuttgart": (5, -10),
        "1. FC Heidenheim 1846": (-30, -15),
    }
    for r in pd.concat([t.nlargest(3, "man"), t.nsmallest(2, "man")]).itertuples():
        a.annotate(
            short(r.club),
            (r.man, r.d_label),
            xytext=offsets.get(r.club, (5, -3)),
            textcoords="offset points",
            fontsize=8.5,
            color=INK2,
        )
    a.set_xlabel("Man-marking share (mid-block)")
    a.set_ylabel("Distance to own label template\n(EMD, spread units)")
    panel_title(a, "a) More man-marking, further from the label", "One point per club")

    # b) mean spread of the block within a match, by man-marking quartile
    b.bar(range(4), q.spread, color=C[0], width=0.6, edgecolor=SURFACE)
    for i, v in enumerate(q.spread):
        b.text(i, v + 0.004, f"{v:.2f}", ha="center", fontsize=9, color=INK)
    b.set_xticks(range(4))
    b.set_xticklabels(q.index, fontsize=8.5)
    b.set_ylim(0.35, 0.53)
    b.set_xlabel("Man-marking quartile of team-matches")
    b.set_ylabel("Block spread within the match\n(mean EMD between phases)")
    panel_title(b, "b) More man-marking, less stable block", f"{len(ins)} team-matches")
    style(a)
    style(b)

    if name:
        save(fig, name)
    return fig


# --------------------------------------------------------------------- 3. coach changes
def match_man(g, rng, n_boot=1000):
    """Man share (man-marking + pressing) of a team-match, phases weighted by length,
    with a bootstrap 95% interval over its phases."""
    w, v = g["T"].to_numpy(float), (g["man"] + g["press"]).to_numpy()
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


def draw_coach_figure(clubs=CLUBS, name=None):
    """Figure 3: one row per club; shape distance between its matches (left) and its
    man share per match (right), with the coach change marked."""
    ids = {v: k for k, v in club_names().items()}
    dates = match_dates()
    changes = pd.read_csv(COACH_CHANGES_FILE, parse_dates=["date"])
    phases, _, means = team_match_means()
    H = pd.read_parquet(MID / "phases.parquet")
    league = np.average(H.man + H.press, weights=H["T"])
    rng = np.random.default_rng(0)

    fig = plt.figure(figsize=(10, 3.9 * len(clubs)))
    rows = np.atleast_1d(fig.subfigures(len(clubs), 1, hspace=0.04))
    for r, (sf, (club, coach, took_office)) in enumerate(zip(rows, clubs)):
        # the old coach left on out_date, the new one took over on in_date
        ch = changes[(changes.club == club) & (changes.incoming == coach)].iloc[0]
        out_date = ch.date
        in_date = pd.Timestamp(took_office) if took_office else ch.date

        # row header: club name and what the red line means
        sf.text(0.005, 0.985, club, fontsize=12, weight="bold", va="top", color=INK)
        sf.text(
            0.005,
            0.925,
            f"Red line = coaching change ({coach}, {in_date:%-d %B %Y})",
            fontsize=9.5,
            style="italic",
            va="top",
            color=INK2,
        )
        axes = sf.subplots(1, 2, gridspec_kw={"width_ratios": [1, 1.7]})
        sf.subplots_adjust(left=0.07, right=0.97, top=0.74, bottom=0.1, wspace=0.28)
        letters = "abcdefghij"[2 * r : 2 * r + 2]

        # left: shape distance between the club's matches, in date order
        keys, D = club_matrix(ids[club], phases, means, dates)
        d = dates.loc[[k.split("_")[0] for k in keys]]
        n = len(keys)
        ax = axes[0]
        ax.imshow(
            D,
            cmap="Blues_r",
            vmin=np.percentile(D[D > 0], 2),
            vmax=np.percentile(D[D > 0], 98),
        )
        j = int((d < in_date).sum()) - 0.5
        ax.axhline(j, color=LINE_C, lw=1.8)
        ax.axvline(j, color=LINE_C, lw=1.8)
        # a tick at the first match of every other month
        new_month = [
            i for i in range(n) if i == 0 or d.iloc[i].month != d.iloc[i - 1].month
        ]
        ticks = new_month[::2]
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"{x:%b}" for x in d.iloc[ticks]], fontsize=8.5, color=INK2)
        ax.set_yticks(ticks)
        ax.set_yticklabels([f"{x:%b}" for x in d.iloc[ticks]], fontsize=8.5, color=INK2)
        panel_title(
            ax,
            f"{letters[0]}) Shape distance between matches",
            "Darker color indicates higher similarity",
        )

        # right: man share per match, with the mean under each coach (interim in gray)
        ax = axes[1]
        Hc = H[H.TeamId == ids[club]]
        M = (
            Hc.groupby("MatchId")
            .apply(match_man, rng=rng)
            .join(dates)
            .sort_values("date")
        )
        per_phase = Hc.set_index("MatchId")
        pre = M[M.date < out_date]
        interim = M[(M.date >= out_date) & (M.date < in_date)]
        post = M[M.date >= in_date]

        ax.plot(M.date, M.man, color=C[0], lw=1, alpha=0.35, zorder=2)
        for g, c in ((pre, C[0]), (interim, NOISE), (post, C[0])):
            ax.errorbar(
                g.date,
                g.man,
                yerr=[g.man - g.lo, g.hi - g.man],
                fmt="o",
                ms=4,
                color=c,
                ecolor=c,
                elinewidth=1,
                zorder=3,
            )
        for g in (pre, post):  # mean over all phases under the coach, as a bar
            sel = per_phase.loc[g.index]
            mu = np.average(sel.man + sel.press, weights=sel["T"])
            ax.hlines(mu, g.date.min(), g.date.max(), color=INK, lw=2, zorder=4)
            ax.annotate(
                f"{mu:.2f}",
                (g.date.max(), mu),
                xytext=(4, 0),
                textcoords="offset points",
                va="center",
                fontsize=9,
                bbox={
                    "boxstyle": "square,pad=0.1",
                    "facecolor": SURFACE,
                    "edgecolor": "none",
                },
                zorder=5,
            )
        ax.axhline(league, color=INK2, lw=0.8, ls="--", zorder=1)
        ax.annotate(
            f"League mean {league:.2f}",
            (M.date.max(), league),
            xytext=(0, 3),
            textcoords="offset points",
            ha="right",
            fontsize=8,
            color=INK2,
        )
        ax.axvline(in_date, color=LINE_C, lw=1.8, zorder=1)
        if len(interim):
            ax.axvline(out_date, color=INK2, lw=0.8, ls=":", zorder=1)
        ax.set_ylim(0.1, 0.65)
        ax.set_ylabel("Man-marking share\n(mid-block, per match)", fontsize=9)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        style(ax)
        panel_title(
            ax,
            f"{letters[1]}) Man-orientation per match",
            "95% intervals; black bars = mean per coach"
            + ("; gray = interim matches" if len(interim) else ""),
        )
    if name:
        save(fig, name)
    return fig


if __name__ == "__main__":
    draw_pipeline_figure(load_pipeline_data(), name="fig_pipeline")
    draw_clubs_figure(name="fig_clubs_marking")
    draw_coach_figure(name="fig_coach_changes")
