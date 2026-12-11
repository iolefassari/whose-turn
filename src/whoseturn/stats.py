"""Descriptive statistics of floor management: what the timing itself looks like."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .intervals import EPS


def same_speaker_gaps(seg: pd.DataFrame) -> pd.Series:
    """Silences between consecutive speech segments of the same speaker, in seconds."""
    s = seg.sort_values(["meeting", "speaker", "start"])
    gap = s.start - s.groupby(["meeting", "speaker"]).end.shift()
    return gap.dropna()


def floor_transfer_offsets(ipus: pd.DataFrame, floor_min_s: float = 1.0) -> pd.DataFrame:
    """Between-speaker transitions among floor-holding IPUs (Heldner & Edlund 2010).

    For every IPU of at least ``floor_min_s`` we look at the IPU that held the floor
    before it (the one ending last among those that started earlier). If that IPU is
    by another speaker and the new one outlasts it, the floor changed hands, and the
    floor transfer offset is new onset minus old offset: positive for a gap, negative
    for an overlap. IPUs fully inside someone else's IPU are not transitions.
    """
    rows = []
    floor = ipus[(ipus.end - ipus.start) >= floor_min_s - EPS]
    for meeting, g in floor.groupby("meeting", sort=True):
        best_end, best_spk = -math.inf, None
        for v in g.sort_values(["start", "end"]).itertuples():
            if best_spk is not None and best_spk != v.speaker and v.end > best_end + EPS:
                rows.append((meeting, best_spk, v.speaker, v.start - best_end))
            if v.end > best_end:
                best_end, best_spk = v.end, v.speaker
    return pd.DataFrame(rows, columns=["meeting", "from_speaker", "to_speaker", "fto_s"])


def share_table(values: pd.Series, edges: list[float], labels: list[str]) -> pd.DataFrame:
    """Counts and shares of ``values`` in the bins defined by ``edges``."""
    cut = pd.cut(values, bins=[-np.inf, *edges, np.inf], labels=labels, right=False)
    n = cut.value_counts().reindex(labels)
    return pd.DataFrame({"n": n, "share": n / n.sum()})
