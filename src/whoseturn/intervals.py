"""Speech intervals, inter-pausal units and fast activity queries."""
from __future__ import annotations

import numpy as np
import pandas as pd

EPS = 1e-6


def bridge(seg: pd.DataFrame, max_gap: float) -> pd.DataFrame:
    """Inter-pausal units: merge same-speaker intervals separated by less than ``max_gap`` seconds.

    Overlapping or touching intervals of the same speaker are merged as well, so the
    result has, for every speaker, sorted and non-overlapping intervals.
    """
    out = []
    for (meeting, speaker), g in seg.groupby(["meeting", "speaker"], sort=True):
        g = g.sort_values(["start", "end"])
        s, e = g.start.to_numpy(float), g.end.to_numpy(float)
        cur_s, cur_e = s[0], e[0]
        for a, b in zip(s[1:], e[1:]):
            if a - cur_e < max_gap - EPS:
                cur_e = max(cur_e, b)
            else:
                out.append((meeting, speaker, cur_s, cur_e))
                cur_s, cur_e = a, b
        out.append((meeting, speaker, cur_s, cur_e))
    ipus = pd.DataFrame(out, columns=["meeting", "speaker", "start", "end"])
    return ipus.sort_values(["meeting", "start", "end", "speaker"]).reset_index(drop=True)


class Timeline:
    """Speech activity of one meeting: per-speaker sorted, non-overlapping intervals."""

    def __init__(self, ipus: pd.DataFrame, floor_min_s: float = 1.0):
        if ipus.meeting.nunique() != 1:
            raise ValueError("a Timeline holds exactly one meeting")
        self.meeting = ipus.meeting.iloc[0]
        self.speakers = sorted(ipus.speaker.unique())
        self._s: dict[str, np.ndarray] = {}
        self._e: dict[str, np.ndarray] = {}
        self._cum: dict[str, np.ndarray] = {}
        self._floor_e: dict[str, np.ndarray] = {}
        for spk, g in ipus.groupby("speaker"):
            g = g.sort_values("start")
            s, e = g.start.to_numpy(float), g.end.to_numpy(float)
            if len(s) > 1 and (s[1:] < e[:-1] - EPS).any():
                raise ValueError(f"overlapping intervals for {spk} in {self.meeting}: bridge() them first")
            self._s[spk], self._e[spk] = s, e
            self._cum[spk] = np.concatenate([[0.0], np.cumsum(e - s)])
            self._floor_e[spk] = e[(e - s) >= floor_min_s - EPS]
        order = np.argsort(ipus.start.to_numpy(float), kind="stable")
        self.all_start = ipus.start.to_numpy(float)[order]
        self.all_end = ipus.end.to_numpy(float)[order]
        self.all_speaker = ipus.speaker.to_numpy()[order]

    def speech(self, speaker: str, a: float, b: float) -> float:
        """Seconds of speech by ``speaker`` inside [a, b]."""
        if b <= a or speaker not in self._s:
            return 0.0
        s, e = self._s[speaker], self._e[speaker]
        i0 = int(np.searchsorted(e, a, side="right"))   # first interval ending after a
        i1 = int(np.searchsorted(s, b, side="left"))    # first interval starting at or after b
        if i1 <= i0:
            return 0.0
        total = self._cum[speaker][i1] - self._cum[speaker][i0]
        total -= max(0.0, a - s[i0])            # clip the first interval on the left
        total -= max(0.0, e[i1 - 1] - b)        # clip the last interval on the right
        return float(max(total, 0.0))

    def others_speech(self, speaker: str, a: float, b: float) -> float:
        """Seconds of speech by everyone except ``speaker`` inside [a, b] (summed over speakers)."""
        return sum(self.speech(o, a, b) for o in self.speakers if o != speaker)

    def any_speech(self, a: float, b: float) -> float:
        return sum(self.speech(o, a, b) for o in self.speakers)

    def last_end(self, speaker: str, t: float, floor_only: bool = False) -> float:
        """End time of the last interval of ``speaker`` that ended at or before ``t`` (-inf if none)."""
        e = self._floor_e[speaker] if floor_only else self._e[speaker]
        i = int(np.searchsorted(e, t + EPS, side="right"))
        return float(e[i - 1]) if i > 0 else float("-inf")

    def next_onsets(self, t: float) -> tuple[float, list[str]]:
        """Time of the first interval onset at or after ``t`` and the speaker(s) starting then."""
        i = int(np.searchsorted(self.all_start, t - EPS, side="left"))
        if i >= len(self.all_start):
            return float("nan"), []
        t_on = self.all_start[i]
        j = i
        while j < len(self.all_start) and self.all_start[j] <= t_on + EPS:
            j += 1
        return float(t_on), sorted(set(self.all_speaker[i:j]))
