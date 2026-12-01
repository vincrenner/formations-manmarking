"""Split of the stable variation between mid-block phases (noise-corrected), as one bar:
label only, the part label and team share, team only, match and line-up within the
match. Brackets give the label's share (above, with the shared part) and the team's
(below); 95% intervals from half-samples of matches (scripts.decomposition_ci).

    python -m scripts.decomposition_figure

Reads results/tables/decomposition_ci.csv (scripts.decomposition_ci); writes
results/figures/<--name>.pdf and .svg (default fig_decomposition).
"""

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import Patch

from config import TABLES_PATH
from scripts.figures import DECOMP_COLORS, GRID, INK, INK2, SURFACE, save

# the bar's parts: (column in decomposition_ci.csv, fill, hatch, white text)
PARTS = [
    ("label_only", DECOMP_COLORS["label"], None, True),
    ("shared", DECOMP_COLORS["TeamId"], DECOMP_COLORS["label"], False),
    ("team_only", DECOMP_COLORS["TeamId"], None, False),
    ("team_match", DECOMP_COLORS["team_match"], None, True),
    ("seg", DECOMP_COLORS["seg"], None, False),
]
LEGEND = {
    "label_only": "Label only",
    "shared": "Label and team",
    "team_only": "Team only",
    "team_match": "Match",
    "seg": "Line-up within the match",
}
H = 0.5  # bar height
SPLIT_NAMES = {"label_only": "Label\nonly", "shared": "Label and\nteam"}


def pct(v):
    return f"{100 * v:.0f}"


def bracket(ax, x0, x1, y, text, up):
    """A bracket over [x0, x1] at height y, ticks toward the bar, text away from it."""
    tick = -0.07 if up else 0.07
    ax.plot([x0, x0, x1, x1], [y + tick, y, y, y + tick], color=INK2, lw=0.7)
    ax.text((x0 + x1) / 2, y + (0.04 if up else -0.04), text, ha="center",
            va="bottom" if up else "top", fontsize=8, color=INK)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--name", default="fig_decomposition")
    a = a.parse_args()

    t = pd.read_csv(TABLES_PATH / "decomposition_ci.csv").set_index("part")

    fig, ax = plt.subplots(figsize=(6.5, 1.55))
    left, edges = 0.0, {}
    for part, fill, hatch, white in PARTS:
        v = 100 * t.estimate[part]
        ax.barh(0, v, left=left, height=H, color=fill, lw=0,
                hatch="////" if hatch else None, edgecolor=hatch or fill)
        ax.text(left + v / 2, 0, f"{v:.0f}%", ha="center", va="center", fontsize=8.5,
                color=SURFACE if white else INK,
                bbox=None if not hatch else dict(fc=fill, ec="none", pad=0.6))
        edges[part] = (left, left + v)
        left += v
    for x in [e[0] for e in edges.values()][1:]:  # white gaps between the parts
        ax.plot([x, x], [-H / 2, H / 2], color=SURFACE, lw=1.5)

    def total(part):
        return (f"{part.capitalize()} {pct(t.estimate[part])}% "
                f"({pct(t.lo[part])}–{pct(t.hi[part])})")

    bracket(ax, edges["label_only"][0], edges["shared"][1], H / 2 + 0.08, total("label"),
            up=True)
    bracket(ax, edges["shared"][0], edges["team_only"][1], -H / 2 - 0.08, total("team"),
            up=False)

    ax.set_xlim(0, 100)
    ax.set_ylim(-H / 2 - 0.3, H / 2 + 0.3)
    ax.axis("off")
    handles = [Patch(facecolor=fill, edgecolor=hatch or fill, hatch="////" if hatch else None,
                     lw=0, label=LEGEND[part]) for part, fill, hatch, _ in PARTS]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=5,
              frameon=False, fontsize=8, handlelength=1.2, columnspacing=1.2)
    print(f"stable: {pct(t.estimate.stable)}% of all variation "
          f"({pct(t.lo.stable)}–{pct(t.hi.stable)})")
    save(fig, a.name)
    draw_dots(t, f"{a.name}_dots")
    draw_waterfall(t, f"{a.name}_waterfall")
    draw_waterfall_split(t, f"{a.name}_waterfall_split")


def draw_waterfall(t, name):
    """The bar as a waterfall: label and team each in full, the part they share on a row
    between them (starting where label only ends), then match and line-up, each starting
    where the one before ends; a dashed line marks where the shared part ends in the
    team bar. Each bar but the shared one is solid up to its lower 95% bound, grey from
    there to the upper bound, a tick at the estimate."""
    e = {p: 100 * t.estimate[p] for p in t.index}
    lab, team = DECOMP_COLORS["label"], DECOMP_COLORS["TeamId"]
    x_match = e["label_only"] + e["team"]
    rows = [  # (part, name, fill, hatch, start, italic)
        ("label", "Label", lab, None, 0.0, False),
        ("shared", "(Label and team)", team, lab, e["label_only"], True),
        ("team", "Team", team, None, e["label_only"], False),
        ("team_match", "Match", DECOMP_COLORS["team_match"], None, x_match, False),
        ("seg", "Line-up within the match", DECOMP_COLORS["seg"], None,
         x_match + e["team_match"], False),
    ]
    fig, ax = plt.subplots(figsize=(6.5, 1.5))
    h = 0.62
    ys = [0, -0.65, -1.3, -2.3, -3.3]  # the thin shared row sits close between its two
    for k, (part, label, fill, hatch, x0, italic) in enumerate(rows):
        y = ys[k]
        lo, est, hi = (100 * t[c][part] for c in ("lo", "estimate", "hi"))
        if part == "shared":  # no interval: it only marks the overlap of label and team
            ax.barh(y, est, left=x0, height=h / 2, color=fill, lw=0, hatch="////",
                    edgecolor=hatch)
            ax.text(x0 + est + 0.8, y, f"{est:.0f}%", ha="left", va="center",
                    fontsize=7.5, color=INK)
        else:
            ax.barh(y, lo, left=x0, height=h, color=fill, lw=0,
                    hatch="////" if hatch else None, edgecolor=hatch or fill)
            ax.barh(y, hi - lo, left=x0 + lo, height=h, color="#c9c8c4", lw=0)
            ax.plot([x0 + est] * 2, [y - h / 2, y + h / 2], color=INK, lw=0.9)
            ax.text(x0 + hi + 0.8, y, f"{est:.0f}% ({lo:.0f}–{hi:.0f})", ha="left",
                    va="center", fontsize=7.5, color=INK)
        ax.text(-1.2, y, label, ha="right", va="center", fontsize=8, color=INK2,
                style="italic" if italic else "normal")
        if k < len(rows) - 1:  # connector to where the next row starts
            y1 = ys[k + 1] + (h / 4 if rows[k + 1][0] == "shared" else h / 2)
            y0 = y - (h / 4 if part == "shared" else h / 2)
            ax.plot([rows[k + 1][4]] * 2, [y0, y1], color=INK2,
                    lw=0.5, ls=(0, (1.5, 1.5)), zorder=0)
    # the shared part ends where the label ends; the line runs on through the team bar
    ax.plot([e["label"]] * 2, [-h / 2, ys[2] - h / 2], color=INK2, lw=0.8,
            ls=(0, (3, 2)), zorder=3)
    ax.set_xlim(0, 102)  # the last part's upper bound passes 100
    ax.set_xticks(range(0, 101, 20))
    ax.set_yticks([])
    ax.spines[["left", "top", "right"]].set_visible(False)
    ax.spines["bottom"].set_color(INK2)
    ax.tick_params(axis="x", labelsize=7.5, colors=INK2)
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.set_xlabel("Share of the stable variation (%)", fontsize=8, color=INK)
    save(fig, name)


def draw_waterfall_split(t, name):
    """The waterfall with the label row split into label only and the part it shares
    with team (hatched), the parts named above and their shares below; then team only,
    match and line-up, each starting where the one before ends. Totals and 95%
    intervals right of each bar. Each bar is solid up to its lower 95% bound,
    grey from there to the upper bound, a tick at the estimate."""
    e = {p: 100 * t.estimate[p] for p in t.index}
    lab, team = DECOMP_COLORS["label"], DECOMP_COLORS["TeamId"]
    x_match = e["label"] + e["team_only"]
    rows = [  # (total, name, start, [(part, fill, hatch)])
        ("label", "Label", 0.0, [("label_only", lab, None), ("shared", team, lab)]),
        ("team_only", "Team only", e["label"], [("team_only", team, None)]),
        ("team_match", "Match", x_match, [("team_match", DECOMP_COLORS["team_match"], None)]),
        ("seg", "Line-up within the match", x_match + e["team_match"],
         [("seg", DECOMP_COLORS["seg"], None)]),
    ]
    ys = [0, -1, -2, -3]  # the shares below the label row sit left of team only
    fig, ax = plt.subplots(figsize=(6.5, 1.8))
    h = 0.62
    for y, (total, label, x0, parts) in zip(ys, rows):
        lo, est, hi = (100 * t[c][total] for c in ("lo", "estimate", "hi"))
        left = x0
        for part, fill, hatch in parts:  # the parts, cut at the lower bound
            w = min(e[part], x0 + lo - left)
            ax.barh(y, w, left=left, height=h, color=fill, lw=0,
                    hatch="////" if hatch else None, edgecolor=hatch or fill)
            if len(parts) > 1:
                ax.text(left + e[part] / 2, y - h / 2 - 0.06, f"{e[part]:.0f}%",
                        ha="center", va="top", fontsize=7, color=INK2,
                        style="italic" if part == "shared" else "normal")
            if total == "label":  # name the parts above the label row
                ax.text(left + e[part] / 2, y + h / 2 + 0.06, SPLIT_NAMES[part],
                        ha="center", va="bottom", fontsize=6.5, color=INK2,
                        linespacing=1.0, style="italic" if part == "shared" else "normal")
            left += e[part]
        for x in [x0 + e[p] for p, *_ in parts[:-1]]:  # white gap between the parts
            ax.plot([x, x], [y - h / 2, y + h / 2], color=SURFACE, lw=1.2)
        ax.barh(y, hi - lo, left=x0 + lo, height=h, color="#c9c8c4", lw=0)
        ax.plot([x0 + est] * 2, [y - h / 2, y + h / 2], color=INK, lw=0.9)
        ax.text(x0 + hi + 0.8, y, f"{est:.0f}% ({lo:.0f}–{hi:.0f})", ha="left",
                va="center", fontsize=7.5, color=INK)
        ax.text(-1.2, y, label, ha="right", va="center", fontsize=8, color=INK2)
    for k in range(len(rows) - 1):  # connector to where the next row starts
        ax.plot([rows[k + 1][2]] * 2, [ys[k] - h / 2, ys[k + 1] + h / 2], color=INK2,
                lw=0.5,
                ls=(0, (1.5, 1.5)), zorder=0)
    ax.set_xlim(0, 102)  # the last part's upper bound passes 100
    ax.set_xticks(range(0, 101, 20))
    ax.set_yticks([])
    ax.spines[["left", "top", "right"]].set_visible(False)
    ax.spines["bottom"].set_color(INK2)
    ax.tick_params(axis="x", labelsize=7.5, colors=INK2)
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.set_xlabel("Share of the stable variation (%)", fontsize=8, color=INK)
    save(fig, name)


def draw_dots(t, name):
    """The alternative: every part and the two totals as a dot with its interval."""
    rows = [  # (part, name, colour, total)
        ("label", "Label, total", DECOMP_COLORS["label"], True),
        ("label_only", "Label only", DECOMP_COLORS["label"], False),
        ("shared", "Label and team", DECOMP_COLORS["label"], False),
        ("team", "Team, total", DECOMP_COLORS["TeamId"], True),
        ("team_only", "Team only", DECOMP_COLORS["TeamId"], False),
        ("team_match", "Match", DECOMP_COLORS["team_match"], True),
        ("seg", "Line-up within the match", DECOMP_COLORS["seg"], True),
    ]
    fig, ax = plt.subplots(figsize=(4.2, 2.0))
    for k, (part, label, c, tot) in enumerate(rows):
        y = -k - (k >= 3) * 0.4 - (k >= 5) * 0.4  # gaps between label, team, the rest
        ax.plot([100 * t.lo[part], 100 * t.hi[part]], [y, y], color=c, lw=1.6,
                solid_capstyle="butt")
        ax.scatter(100 * t.estimate[part], y, s=28 if tot else 18, color=c,
                   edgecolor=SURFACE, lw=0.6, zorder=3)
        ax.text(-1.5, y, label, ha="right", va="center", fontsize=8,
                color=INK if tot else INK2)
    ax.set_xlim(0, 55)
    ax.set_yticks([])
    ax.spines[["left", "top", "right"]].set_visible(False)
    ax.spines["bottom"].set_color(INK2)
    ax.tick_params(axis="x", labelsize=7.5, colors=INK2)
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.set_xlabel("Share of the stable variation (%), 95% interval", fontsize=8, color=INK)
    save(fig, name)


if __name__ == "__main__":
    main()
