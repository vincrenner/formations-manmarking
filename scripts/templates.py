"""How much does a phase look like its label? Nearest label templates, out of fold.

    python -m scripts.templates [--folds 5]

Per phase (build-up, mid-block, low-block; one of the 8 labels): its size-normalized
shape, the EMD to each label template (the role-aligned mean shape of up to 1500 phases
per label from the other folds; folds by match, so the team is seen), `d_label` =
distance to the template of its own label, and the nearest template's label. Writes
results/tables/template_scores.csv (macro F1 on 8 labels and on 5 block classes,
agreement, back line) and the per-phase table CACHE_PATH/templates.parquet.
"""

import argparse
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from config import CACHE_PATH, TABLES_PATH
from formations.phases import F, labelled_shapes, merged
from formations.roles import emd, mean_shape

warnings.filterwarnings("ignore")


def folds_by(groups, n_folds, seed=0):
    """Fold index per row, groups assigned to folds at random."""
    g = pd.Series(groups)
    u = g.unique().copy()
    np.random.default_rng(seed).shuffle(u)
    fold_of = {k: i % n_folds for i, k in enumerate(u)}
    return g.map(fold_of).to_numpy()


def oof_distances(S, y, fold, per_class=1500, seed=0):
    """[N, 8] EMD of every shape to the label templates fitted on the other folds."""
    rng = np.random.default_rng(seed)
    d = np.full((len(S), 8), np.nan)
    for f in np.unique(fold):
        tr, te = fold != f, fold == f

        # one template per label: the mean shape of up to per_class training phases
        tm = []
        for c in range(8):
            ii = np.flatnonzero(tr & (y == c))
            ii = rng.choice(ii, min(per_class, len(ii)), replace=False)
            tm.append(mean_shape(list(S[ii]))[0])
        d[te] = [[emd(t, s) for t in tm] for s in S[te]]
    return d


def scores(y, pred, w):
    """Agreement of the nearest template with the label (w: phase lengths)."""
    # back line = first digit of the label (4 or 5)
    back = np.array([int(F[i][0]) for i in pred]) == np.array([int(F[i][0]) for i in y])
    return dict(
        n=len(y),
        f1_8=f1_score(y, pred, labels=range(8), average="macro", zero_division=0),
        f1_5=f1_score(
            merged(y), merged(pred), labels=range(5), average="macro", zero_division=0
        ),
        acc_8=float((pred == y).mean()),
        acc_8_weighted=float(np.average(pred == y, weights=w)),
        acc_5=float((merged(pred) == merged(y)).mean()),
        backline=float(back.mean()),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, default=5)
    args = ap.parse_args()

    phases, X = labelled_shapes()
    print(f"{len(phases)} phases: {phases.ptype.value_counts().to_dict()}")
    y, w = phases.y.to_numpy(), phases.seconds.to_numpy()
    fold = folds_by(phases.MatchId, args.folds)  # folds by match: teams are seen

    rows = []
    for ptype in ("build-up", "mid-block", "low-block"):
        m = (phases.ptype == ptype).to_numpy()
        d = oof_distances(X[m], y[m], fold[m])
        pred = d.argmin(1)
        r = scores(y[m], pred, w[m])
        rows.append(dict(ptype=ptype, **r))
        phases.loc[m, "pred"] = pred
        phases.loc[m, "d_label"] = d[np.arange(len(d)), y[m]]
        print(ptype, {k: round(v, 3) for k, v in r.items()}, flush=True)

    phases["agree"] = phases.pred == phases.y
    TABLES_PATH.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(TABLES_PATH / "template_scores.csv", index=False)
    phases.to_parquet(CACHE_PATH / "templates.parquet", index=False)


if __name__ == "__main__":
    main()
