"""One pass over the tracking data: phase mean positions, own substitutions, clock
offsets and match dates.

    python -m scripts.prepare [--workers 20]

Writes CACHE_PATH/{phase_means.npz, substitutions.parquet, clock_offsets.parquet,
match_dates.parquet} (formations/phases.py).
"""

import argparse

from config import WORKERS
from formations.phases import prepare

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=WORKERS)
    a = ap.parse_args()
    prepare(a.workers)
