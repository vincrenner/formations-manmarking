"""Builds notebooks/abstract_figures.ipynb from scripts/figures.py and runs it.

    python -m scripts.figures_notebook

The notebook holds the plotting code of scripts/figures.py inline, so a figure can be
changed there; the settings (clubs of the coach figure, example phases, SAVE) are in its
first code cell. Edit scripts/figures.py and rerun this to keep the two in sync.
"""

import inspect
import re
import subprocess
import sys

import nbformat as nbf

import scripts.figures as fg
from config import REPO_ROOT

OUT = REPO_ROOT / "notebooks" / "abstract_figures.ipynb"
SETTINGS = (
    "CLUBS",
    "PIPELINE_EXAMPLE",
    "PAIR_PERCENTILES",
    "PIPELINE_FONT_SCALE",
)


def module_header():
    """Imports, colors and style of scripts/figures.py, without the Agg backend and the
    settings (which the notebook sets in its first cell)."""
    src = inspect.getsource(fg)
    head = src[src.index("import json") : src.index("\ndef ")]
    head = head.replace('matplotlib.use("Agg")\n', "")
    head = head.replace("Path(__file__).parents[1]", "ROOT")  # no __file__ in a notebook
    for name in SETTINGS:  # the assignment and the comment block right above it
        head = re.sub(
            rf"^(?:#[^\n]*\n)*{name} = (?:\[.*?\n\]|[^\n]*)\n",
            "",
            head,
            flags=re.S | re.M,
        )
    return re.sub(r"\n{3,}", "\n\n", head).strip()


def src(*functions):
    return "\n\n\n".join(inspect.getsource(f).strip() for f in functions)


def main():
    md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
    cells = [
        md(
            "# Abstract figures (Bundesliga 2025/26)\n\n"
            "The three figures of `abstract.md`. Generated from `scripts/figures.py` by "
            "`scripts/figures_notebook.py`; the plotting code is inline below, so it can be "
            "changed here. Needs the tables in `results/tables` and the caches in "
            "`data/cache` (`./run_all.sh`).\n\n"
            "1. **Pipeline** (`fig_pipeline`): from one tracked phase to the decomposition.\n"
            "2. **Man-marking and stability** (`fig_clubs_marking`).\n"
            "3. **Coach changes** (`fig_coach_changes`): Mainz under Fischer, Frankfurt "
            "under Riera."
        ),
        code(
            "# Settings: change these and rerun the plotting cells\n"
            "# CLUBS: [(club, incoming coach)]; his first match is first_match in "
            "coach_changes.csv\n"
            f"CLUBS = {fg.CLUBS!r}\n"
            f"PIPELINE_EXAMPLE = {fg.PIPELINE_EXAMPLE!r}  # Bayern, mid-block, 4-2-3-1\n"
            "# figure 1: percentiles of the example's distances to the other phases, one "
            "pair each\n"
            f"PAIR_PERCENTILES = {fg.PAIR_PERCENTILES!r}\n"
            "# figure 1: factor on all its text, for printing at text width\n"
            f"PIPELINE_FONT_SCALE = {fg.PIPELINE_FONT_SCALE!r}\n"

            "SAVE = False  # True: overwrite the PDFs in results/figures"
        ),
        code(
            "import os\nfrom pathlib import Path\n\n"
            'ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()\n'
            "os.chdir(ROOT)\n\n"
            f"{module_header()}\n\n"
            "%matplotlib inline\n"
            '%config InlineBackend.figure_format = "retina"'
        ),
        code(src(fg.save, fg.style, fg.panel_title, fg.short, fg.club_names)),
        md("## Figure 1: pipeline, from one tracked phase to the decomposition"),
        code(
            src(fg.example_tracking, fg.load_pipeline_data)
            + "\n\n\npipeline_data = load_pipeline_data()"
        ),
        code(
            src(
                fg.pitch,
                fg.draw_tracking,
                fg.draw_decomposition,
                fg.fit_to_first,
                fg.connect,
                fg.shape_axes,
                fg.draw_pair,
            )
        ),
        code(src(fg.draw_pipeline_figure)),
        code(
            'fig = draw_pipeline_figure(pipeline_data, name="fig_pipeline" if SAVE else None)'
        ),
        md("## Figure 2: man-marking, distance to the label and block stability"),
        code(src(fg.club_man_intervals, fg.draw_clubs_figure)),
        code('fig = draw_clubs_figure(name="fig_clubs_marking" if SAVE else None)'),
        md("## Figure 3: coach changes"),
        code(
            src(
                fg.match_man,
                fg.distance_scale,
                fg.draw_lower,
                fg.mark_change,
                fg.draw_coach_figure,
            )
        ),
        code(
            'fig = draw_coach_figure(CLUBS, name="fig_coach_changes" if SAVE else None)'
        ),
    ]
    nb = nbf.v4.new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {
        "name": "python3",
        "display_name": "Python 3",
        "language": "python",
    }
    OUT.parent.mkdir(exist_ok=True)
    nbf.write(nb, OUT)
    subprocess.run(
        [
            sys.executable,
            "-m",
            "jupyter",
            "nbconvert",
            "--to",
            "notebook",
            "--execute",
            "--inplace",
            "--ExecutePreprocessor.timeout=1800",
            str(OUT),
        ],
        check=True,
    )
    print(OUT)


if __name__ == "__main__":
    main()
