"""Role-consistent ordering of player positions (Hungarian assignment to a reference
shape).

Players are nodes in no particular order, and over minutes they swap places and get
substituted. Assigning them to the slots of a reference shape by minimum total distance
gives every position a role, so shapes can be averaged slot by slot (Bialkowski et al.
2014).
"""

import numpy as np
from scipy.optimize import linear_sum_assignment


def assignment(reference, shape):
    """Index array `perm` such that shape[perm] puts every player into the matching
    slot of `reference`."""
    cost = np.linalg.norm(reference[:, None] - shape[None], axis=2)
    return linear_sum_assignment(cost)[1]


def align(reference, shape):
    """`shape` reordered so that its players sit in the reference's role slots."""
    return shape[assignment(reference, shape)]


def emd(a, b):
    """Earth mover's distance between two equally sized, equally weighted point sets:
    the mean distance of the optimal one-to-one matching [same unit as the
    coordinates]."""
    return float(np.linalg.norm(align(a, b) - a, axis=1).mean())


def normalize(shapes, how="aniso"):
    """Remove position and size from shapes [n, d] or [N, n, d].

    d = 2, or 4 for a pair of 2-d states.

    Centroid at the origin always. `how="aniso"`: unit standard deviation per coordinate
    (the arrangement only, block width and depth removed; distances are then in spread
    units, not metres). `how="iso"`: unit RMS radius per 2-d state (aspect ratio kept).
    `how=None` / "none": centring only. NaN players are ignored.
    """
    x = np.asarray(shapes, dtype=float)
    x = x - np.nanmean(x, axis=-2, keepdims=True)
    if how in (None, "none"):
        return x
    if how == "aniso":
        return x / np.nanstd(x, axis=-2, keepdims=True)
    if how == "iso":
        # each 2-d state separately: divide by its RMS distance from the centroid
        parts = [x[..., i : i + 2] for i in range(0, x.shape[-1], 2)]
        rms = [
            np.sqrt(
                np.nanmean((p**2).sum(axis=-1, keepdims=True), axis=-2, keepdims=True)
            )
            for p in parts
        ]
        return np.concatenate([p / r for p, r in zip(parts, rms)], axis=-1)
    raise ValueError(how)


def mean_shape(shapes, iterations=10, tol=1e-4):
    """Iteratively refined mean of role-aligned shapes.

    Starts from the shape whose centroid is closest to the mean centroid, aligns every
    shape to the current reference and replaces the reference by the mean, until it
    stops moving.

    Returns:
        (mean [n, 2], aligned shapes [N, n, 2])
    """
    # start from the most "central" shape, so the first alignment is not arbitrary
    centroids = np.stack([s.mean(axis=0) for s in shapes])
    reference = shapes[
        int(np.argmin(np.linalg.norm(centroids - centroids.mean(axis=0), axis=1)))
    ]

    for _ in range(iterations):
        new = np.stack([align(reference, s) for s in shapes]).mean(axis=0)
        moved = np.linalg.norm(new - reference)
        reference = new
        if moved < tol:
            break
    return reference, np.stack([align(reference, s) for s in shapes])
