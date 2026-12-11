"""Recovering short pauses from the audio.

The AMI reference timing comes from forced alignment inside manually segmented
stretches of speech: silences shorter than about a second are absorbed into the
words (results/v0). The within-turn pauses of a few hundred milliseconds, which are
exactly what makes the decision "may I speak now?" hard, have to be found in the
signal.

The method is deliberately simple and inspectable, in the spirit of Praat's
silence detection:

1. intensity in dB in 10 ms frames, after an 80 Hz high-pass;
2. a frame is silent when it lies more than ``drop_db`` below the speaker's own
   speech level (and never less than ``floor_margin_db`` above the background level
   of the meeting);
3. only stretches where the reference says that this speaker, and nobody else, is
   talking are analysed, so another voice can never be mistaken for the speaker;
4. silent runs of at least ``min_pause_s`` split a reference segment into
   inter-pausal units, and silence at the edges of a segment is trimmed.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class PauseConfig:
    hop_s: float = 0.010            # frame length and step
    highpass_hz: float = 80.0       # removes rumble before measuring intensity
    level_quantile: float = 0.95    # a speaker's speech level: this quantile of their solo frames
    drop_db: float = 25.0           # silent = this far below the speech level (Praat's default)
    floor_margin_db: float = 6.0    # ... but at least this far above the background level
    min_pause_s: float = 0.2        # shorter silences (stop closures, weak fricatives) are not pauses
    min_sounding_s: float = 0.05    # shorter bursts inside a silence (clicks, lip smacks) do not end it
    min_trim_s: float = 0.05        # silence at the edge of a segment is trimmed if at least this long
    guard_s: float = 0.05           # frames this close to another speaker's speech are not analysed


def frame_db(wav: np.ndarray, sr: int, cfg: PauseConfig = PauseConfig()) -> np.ndarray:
    """Intensity per frame in dB (re full scale). Frame k covers [k*hop, (k+1)*hop)."""
    x = np.asarray(wav, dtype=np.float64)
    if cfg.highpass_hz > 0:
        from scipy.signal import butter, sosfilt

        x = sosfilt(butter(2, cfg.highpass_hz, btype="highpass", fs=sr, output="sos"), x)
    hop = int(round(cfg.hop_s * sr))
    n = len(x) // hop
    energy = np.mean(x[: n * hop].reshape(n, hop) ** 2, axis=1)
    return 10.0 * np.log10(energy + 1e-12)


def _mask(n: int, hop_s: float, starts: np.ndarray, ends: np.ndarray, dilate_s: float = 0.0) -> np.ndarray:
    """Frames that overlap any interval [start - dilate, end + dilate)."""
    m = np.zeros(n, dtype=bool)
    for a, b in zip(starts, ends):
        i0 = max(int(np.floor((a - dilate_s) / hop_s + 1e-6)), 0)
        i1 = min(int(np.ceil((b + dilate_s) / hop_s - 1e-6)), n)
        if i1 > i0:
            m[i0:i1] = True
    return m


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Half-open index ranges of consecutive True values."""
    if not mask.any():
        return []
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def refine_meeting(ipus: pd.DataFrame, db: np.ndarray,
                   cfg: PauseConfig = PauseConfig()) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split the reference segments of one meeting at the pauses found in the audio.

    ``ipus``: reference segments of one meeting (meeting, speaker, start, end).
    ``db``: frame intensities of that meeting's audio (``frame_db``).
    Returns (refined IPUs, pauses, per-speaker diagnostics).
    """
    hop, n = cfg.hop_s, len(db)
    meeting = ipus.meeting.iloc[0]
    by_spk = {s: (g.start.to_numpy(float), g.end.to_numpy(float)) for s, g in ipus.groupby("speaker")}
    active = {s: _mask(n, hop, a, b) for s, (a, b) in by_spk.items()}
    near = {s: _mask(n, hop, a, b, cfg.guard_s) for s, (a, b) in by_spk.items()}
    anyone = np.any(list(near.values()), axis=0)
    background = float(np.median(db[~anyone])) if (~anyone).sum() >= 100 else float(np.percentile(db, 5))

    refined, pauses, diag = [], [], []
    min_pause = int(round(cfg.min_pause_s / hop))
    min_sound = int(round(cfg.min_sounding_s / hop))
    min_trim = int(round(cfg.min_trim_s / hop))
    for spk, (starts, ends) in by_spk.items():
        others = np.any([near[o] for o in near if o != spk], axis=0) if len(near) > 1 else np.zeros(n, dtype=bool)
        solo = active[spk] & ~others
        basis = solo if solo.sum() >= 50 else active[spk]
        level = float(np.quantile(db[basis], cfg.level_quantile)) if basis.any() else float("nan")
        threshold = max(level - cfg.drop_db, background + cfg.floor_margin_db)
        silent = solo & (db < threshold)
        # short bursts of sound with silence on both sides belong to the silence
        for i0, i1 in _runs(solo & ~silent):
            if i1 - i0 < min_sound and i0 > 0 and i1 < n and silent[i0 - 1] and silent[i1]:
                silent[i0:i1] = True

        n_internal = 0
        for a, b in zip(starts, ends):
            i0 = max(int(np.floor(a / hop + 1e-6)), 0)
            i1 = min(int(np.ceil(b / hop - 1e-6)), n)
            start, cuts = a, []
            end = b
            for r0, r1 in _runs(silent[i0:i1]):
                at_start, at_end = r0 == 0, r1 == i1 - i0
                t0, t1 = (i0 + r0) * hop, (i0 + r1) * hop
                if at_start and at_end:
                    continue                      # nothing but silence: keep the reference as it is
                if at_start:
                    if r1 - r0 >= min_trim:
                        start = t1
                        pauses.append((meeting, spk, a, t1, "lead", a, b))
                elif at_end:
                    if r1 - r0 >= min_trim:
                        end = t0
                        pauses.append((meeting, spk, t0, b, "trail", a, b))
                elif r1 - r0 >= min_pause:
                    cuts.append((t0, t1))
                    pauses.append((meeting, spk, t0, t1, "internal", a, b))
            n_internal += len(cuts)
            for t0, t1 in cuts:
                refined.append((meeting, spk, start, t0, a, b))
                start = t1
            refined.append((meeting, spk, start, end, a, b))
        diag.append({"meeting": meeting, "speaker": spk, "speech_level_db": level, "background_db": background,
                     "threshold_db": threshold, "threshold_from_background": threshold > level - cfg.drop_db + 1e-9,
                     "solo_s": float(solo.sum() * hop), "reference_segments": len(starts),
                     "internal_pauses": n_internal})
    refined = pd.DataFrame(refined, columns=["meeting", "speaker", "start", "end", "ref_start", "ref_end"])
    refined[["start", "end"]] = refined[["start", "end"]].round(3)
    refined = refined[refined.end > refined.start].sort_values(["start", "end", "speaker"]).reset_index(drop=True)
    pauses = pd.DataFrame(pauses, columns=["meeting", "speaker", "start", "end", "kind", "ref_start", "ref_end"])
    pauses[["start", "end"]] = pauses[["start", "end"]].round(3)
    pauses["dur_s"] = (pauses.end - pauses.start).round(3)
    return refined, pauses.sort_values("start").reset_index(drop=True), pd.DataFrame(diag)


def sample_for_listening(pauses: pd.DataFrame, per_bin: int = 4, seed: int = 0,
                         exclude: pd.DataFrame | None = None) -> pd.DataFrame:
    """A small stratified sample of internal pauses to check by ear: short, medium and long.

    ``exclude``: clips (meeting, start, end) whose pauses are left out, such as the sample kept for manual
    annotation, so that nothing heard in this check can shape that measurement.
    """
    p = pauses[pauses.kind == "internal"]
    if exclude is not None and len(exclude):
        inside = np.zeros(len(p), dtype=bool)
        for c in exclude.itertuples():
            inside |= ((p.meeting == c.meeting) & (p.start < c.end) & (p.end > c.start)).to_numpy()
        p = p[~inside]
    bins = {"short (0.2-0.35 s)": (0.2, 0.35), "medium (0.35-0.7 s)": (0.35, 0.7), "long (0.7 s or more)": (0.7, np.inf)}
    out = []
    for i, (name, (lo, hi)) in enumerate(bins.items()):
        g = p[(p.dur_s >= lo - 1e-9) & (p.dur_s < hi - 1e-9)]
        out.append(g.sample(min(per_bin, len(g)), random_state=seed + i).assign(length=name))
    return pd.concat(out, ignore_index=True)
