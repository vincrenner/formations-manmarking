"""EFPI (Bekkers 2025, arXiv:2506.23843): formation recognition by template matching
with linear assignment.

A port of `unravel/soccer/models/formations/efpi.py` of unravelsports 1.2.1
(`EFPI.__assign_formation`, `EFPI.__scale_all_to_bounds`) without its kloppy data layer,
which cannot read the converted tracking data; checked against the package on 2000
phases (identical assignments).

1. Templates: the mplsoccer formations (efpi_templates.json), goalkeeper removed.
2. All candidate templates together are stretched, per axis, from their common bounding
   box onto the bounding box of the observed outfield positions (the templates' relative
   widths and depths survive, their size does not).
3. Per template, the Hungarian algorithm assigns players to template positions at
   minimum total distance. The template with the lowest total wins.

The observed positions are the players' mean positions over a phase (paper eq. 2).

Label mapping. mplsoccer's line-ups are drawn in possession, with the wing-backs in
front of the back three; defending, they drop into the back line, so a back-five label
corresponds to a five-man and a three-man-plus-wing-backs template. LABEL_TEMPLATES lists
the templates that name the same line-up as each label.
"""

import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

TEMPLATES_FILE = Path(__file__).with_name("efpi_templates.json")

# Labels -> mplsoccer templates with the same line-up
# - "5-3-2": the flat three ("532flat"); mplsoccer's "532" has a holding midfielder
#   behind two and is kept as the closest alternative.
# - "5-2-1-2" has no five-at-the-back template; "3412" is the same line-up with the
#   wing-backs in front.
LABEL_TEMPLATES = {
    "4-2-3-1": ["4231"],
    "5-2-2-1": ["5221", "3421"],
    "4-3-3": ["433"],
    "5-3-2": ["532flat", "532", "352"],
    "4-4-2 (flat)": ["442"],
    "5-2-1-2": ["3412"],
    "4-4-2 (diamond)": ["41212"],
    "5-4-1 (flat)": ["541"],
}


def label_templates(strict=False):
    """(templates {name: [10, 2]}, {template name: label}); `strict`: one template per
    label, the one whose digits match the label."""
    xy = json.loads(TEMPLATES_FILE.read_text())["templates"]
    mapping = {k: v[:1] if strict else v for k, v in LABEL_TEMPLATES.items()}
    names = {name: label for label, v in mapping.items() for name in v}
    return {name: np.array(xy[name]["xy"]) for name in names}, names


def scale_to_bounds(templates, coordinates):
    """Templates [K, n, 2] mapped, per axis, from their common bounding box onto the
    bounding box of `coordinates` [n, 2]."""
    lo, hi = templates.min(axis=(0, 1)), templates.max(axis=(0, 1))
    c_lo, c_hi = coordinates.min(axis=0), coordinates.max(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        scale = np.where(hi - lo != 0, (c_hi - c_lo) / (hi - lo), 1)
    return (templates - lo) * scale + c_lo


def assign(coordinates, templates):
    """Name of the best template for [n, 2] outfield positions (attacking toward +x)."""
    names = list(templates)
    forms = scale_to_bounds(np.stack([templates[n] for n in names]), coordinates)
    cost = np.linalg.norm(coordinates[None, :, None] - forms[:, None], axis=-1)
    costs = [c[linear_sum_assignment(c)].sum() for c in cost]
    return names[int(np.argmin(costs))]
