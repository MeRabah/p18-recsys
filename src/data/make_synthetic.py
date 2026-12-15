"""Write a small synthetic dataset in the ``processed_data`` format.

Used by the tests and to try the split / evaluation code without the Amazon
files. Items have a launch date, so later items only get interactions late in
the timeline, which produces real cold-start items in the test part.

Usage::

    python -m src.data.make_synthetic --out /tmp/synthetic_data
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
DAY = 86_400


def make_interactions(
    n_users: int = 300, n_items: int = 120, per_user: int = 8, seed: int = SEED
) -> pd.DataFrame:
    """Generate interactions with popularity skew and item launch dates.

    Args:
        n_users: Number of users.
        n_items: Number of items.
        per_user: Interactions per user.
        seed: Random seed.

    Returns:
        DataFrame with ``user_idx``, ``item_idx``, ``rating``, ``timestamp``
        (day-granular, like ``unixReviewTime``).
    """
    rng = np.random.default_rng(seed)
    start = 1_420_070_400  # 2015-01-01
    horizon = 3 * 365
    launch = np.sort(rng.integers(0, horizon - 30, n_items))  # item i launches on day launch[i]
    pop = rng.zipf(1.6, n_items).astype(float)
    rows = []
    for u in range(n_users):
        days = np.sort(rng.integers(0, horizon, per_user))
        seen: set[int] = set()
        for d in days:
            avail = np.flatnonzero((launch <= d) & ~np.isin(np.arange(n_items), list(seen)))
            if len(avail) == 0:
                continue
            p = pop[avail] / pop[avail].sum()
            i = int(rng.choice(avail, p=p))
            seen.add(i)
            rows.append((u, i, float(rng.integers(1, 6)), start + int(d) * DAY))
    df = pd.DataFrame(rows, columns=["user_idx", "item_idx", "rating", "timestamp"])
    return df.sort_values(["user_idx", "timestamp"], kind="stable").reset_index(drop=True)


def main() -> None:
    """Command-line entry point."""
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out", type=Path, default=Path("synthetic_data"))
    p.add_argument("--seed", type=int, default=SEED)
    args = p.parse_args()
    inter = make_interactions(seed=args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    inter.to_parquet(args.out / "interactions.parquet", index=False)
    n_u, n_i = inter["user_idx"].max() + 1, 120
    pd.DataFrame({"user_idx": np.arange(n_u)}).to_parquet(args.out / "users.parquet", index=False)
    pd.DataFrame({"item_idx": np.arange(n_i)}).to_parquet(args.out / "items.parquet", index=False)
    print(f"{len(inter)} interactions written to {args.out}")


if __name__ == "__main__":
    main()
