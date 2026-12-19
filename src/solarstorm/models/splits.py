"""Time-based validation with no future data leaking into training.

Random K-fold on time series is wrong twice over: neighbouring hours are nearly
identical (so the model "memorises" the test storm from the hour before it), and
features/targets use rolling windows that straddle the split. We therefore use:
  * contiguous blocks in time (train always strictly earlier than validation)
  * an embargo gap between them, longer than the feature look-back + forecast horizon
  * a final, untouched test period covering the most recent solar maximum
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

EMBARGO = pd.Timedelta(days=7)


@dataclass(frozen=True)
class Split:
    name: str
    train_end: pd.Timestamp  # exclusive
    valid_start: pd.Timestamp
    valid_end: pd.Timestamp  # exclusive


# Fixed holdout: train <= 2014, validation 2015-2018 (declining cycle 24), test 2019+
# (solar minimum then the cycle-25 maximum, incl. the May 2024 G5 "Gannon" storm).
TRAIN_END = pd.Timestamp("2015-01-01", tz="UTC")
VALID_END = pd.Timestamp("2019-01-01", tz="UTC")


def holdout_masks(index: pd.DatetimeIndex, embargo: pd.Timedelta = EMBARGO):
    """Boolean masks for train / valid / test with embargo gaps on both boundaries."""
    train = index < TRAIN_END - embargo
    valid = (index >= TRAIN_END) & (index < VALID_END - embargo)
    test = index >= VALID_END
    return train, valid, test


def walk_forward(index: pd.DatetimeIndex, first_valid_year: int = 2007, last_valid_year: int = 2018,
                 embargo: pd.Timedelta = EMBARGO) -> list[tuple[pd.Series, pd.Series, str]]:
    """Expanding-window folds: train on everything before year Y (minus embargo), validate on Y."""
    folds = []
    for year in range(first_valid_year, last_valid_year + 1):
        start = pd.Timestamp(f"{year}-01-01", tz="UTC")
        end = pd.Timestamp(f"{year + 1}-01-01", tz="UTC")
        tr = index < start - embargo
        va = (index >= start) & (index < end)
        if tr.sum() and va.sum():
            folds.append((tr, va, str(year)))
    return folds
