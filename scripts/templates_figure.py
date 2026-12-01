"""The eight label templates of the mid-block: the league's role-aligned mean shape of
all mid-block phases of each label (as in Figure 1), most frequent label first. Drawn on
the pitch as in Figure 1: at the league's median centroid and spread, all enlarged by one
factor so that the widest spans FILL of the pitch width.

    python -m scripts.templates_figure [--ptype mid-block]

Writes results/figures/<--name>.pdf and .svg (default fig_templates).
"""

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from formations.phases import F, labelled_shapes
from formations.roles import mean_shape
from scripts.figures import INK, attack_arrow, save
from scripts.label_shape_figure import (
    draw_pitch,
    draw_template,
    fill_zoom,
    league_block,
    metres,
    title,
)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--ptype", default="mid-block")
    a.add_argument("--name", default="fig_templates")
    a = a.parse_args()

    phases, X = labelled_shapes((a.ptype,))
    y = phases.y.to_numpy()
    order = np.argsort(-np.bincount(y, minlength=len(F)))
    templates = {c: mean_shape(list(X[y == c]))[0] for c in order}
    centre, spread = league_block(phases)
    zoom = fill_zoom(list(templates.values()), spread)
    m = lambda s: metres(s, centre, spread, zoom)

    fig, axes = plt.subplots(2, 4, figsize=(6.5, 2.55))  # text width
    fig.subplots_adjust(wspace=0.08, hspace=0.2)
    for k, (ax, c) in enumerate(zip(axes.flat, order)):
        draw_pitch(ax)
        draw_template(ax, templates[c], F[c], m)
        name = F[c].replace("(", "").replace(")", "")
        title(ax, f"{'abcdefgh'[k]}) {name} ({(y == c).mean():.0%})", 1, fontsize=8.5,
              color=INK)
        print(f"{F[c]}: {(y == c).sum()} phases")
    attack_arrow(axes[0, 0], 105, 0)
    save(fig, a.name)


if __name__ == "__main__":
    main()
