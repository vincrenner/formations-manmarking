"""Baselines for the label templates: EFPI and chance.

    python -m scripts.efpi

The same phases as scripts.templates (build-up, mid-block, low block; one of the 8
labels), scored the same way:
- `efpi`: EFPI (formations/efpi.py) on the phase's mean positions in metres, with the
  mplsoccer templates of the labels (one or more per label); no training.
- `efpi-strict`: the same with one template per label.
- `chance`: labels drawn at random with the class frequencies of the phase type (mean of
  20 draws).
- `templates`: the out-of-fold label templates of scripts.templates, for comparison.
- `templates-metres`: the same templates on the mean positions in metres, centred but
  not size-normalized (does the size normalization lose formation information?).
- `templates-raw`: the same on the mean positions in metres as tracked (not centred).
Writes results/tables/template_baselines.csv.
"""

import numpy as np
import pandas as pd
from tqdm import tqdm

from config import TABLES_PATH
from formations.efpi import assign, label_templates
from formations.phases import F, labelled_shapes, raw_shapes
from scripts.templates import folds_by, oof_distances, scores

CHANCE_DRAWS = 20


def efpi_predictions(S, strict):
    """Class index per shape [N, 10, 2] (metres, attacking toward +x)."""
    templates, label = label_templates(strict)
    index = {f: i for i, f in enumerate(F)}
    return np.array([index[label[assign(s, templates)]] for s in S])


def main():
    phases, X = labelled_shapes()
    R = raw_shapes(phases)
    Rc = R - R.mean(axis=1, keepdims=True)  # centred, in metres
    y, w = phases.y.to_numpy(), phases.seconds.to_numpy()
    fold = folds_by(phases.MatchId, 5)  # as in scripts.templates
    rng = np.random.default_rng(0)

    rows = []
    for ptype in ("build-up", "mid-block", "low-block"):
        m = (phases.ptype == ptype).to_numpy()
        preds = {
            "templates": oof_distances(X[m], y[m], fold[m]).argmin(1),
            "templates-metres": oof_distances(Rc[m], y[m], fold[m]).argmin(1),
            "templates-raw": oof_distances(R[m], y[m], fold[m]).argmin(1),
            "efpi": efpi_predictions(tqdm(R[m], desc=ptype), strict=False),
            "efpi-strict": efpi_predictions(R[m], strict=True),
        }
        for method, pred in preds.items():
            rows.append(dict(ptype=ptype, method=method, **scores(y[m], pred, w[m])))
        draws = [
            scores(y[m], rng.choice(y[m], m.sum()), w[m]) for _ in range(CHANCE_DRAWS)
        ]
        rows.append(dict(ptype=ptype, method="chance", **pd.DataFrame(draws).mean()))
        rows[-1]["n"] = int(m.sum())

    out = pd.DataFrame(rows)
    print(out.round(3).to_string(index=False))
    out.to_csv(TABLES_PATH / "template_baselines.csv", index=False)


if __name__ == "__main__":
    main()
