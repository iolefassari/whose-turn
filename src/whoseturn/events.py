"""Turn-taking decisions at pauses.

An *event* is the end of an inter-pausal unit (IPU) that is followed by silence from
everyone. At the decision time (``min_pause_s`` into the silence) a listener, or a
robot, has to guess what happens next:

* task A, hold or shift: does the same person go on, or does someone else take the floor?
* task B, next speaker: if the floor changes hands, who takes it?

Labels come from the future (who speaks next); every feature computed here uses only
speech that ended before the pause. The definitions follow the usual practice for
shift/hold events at mutual silences (Skantze 2017; Ekstedt & Skantze 2022) and are
close to the gap events of Qi & Skantze (2026); see PROTOCOL.md.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .intervals import EPS, Timeline


@dataclass(frozen=True)
class EventConfig:
    bridge_s: float = 0.2           # same-speaker silences shorter than this do not end an IPU
    pre_window_s: float = 2.0       # the current speaker must have spoken for at least ...
    min_pre_speech_s: float = 1.0   # ... this long in the window before the pause,
    solo_pre_s: float = 1.0         # and alone in the last second
    min_pause_s: float = 0.2        # silence from everyone before the decision is taken
    max_gap_s: float = 3.0          # longer silences are not treated as turn-taking decisions
    post_window_s: float = 2.0      # the next speaker must speak for at least ...
    min_post_speech_s: float = 1.0  # ... this long in the window after the pause,
    solo_post_s: float = 1.0        # and alone in the first second
    floor_min_s: float = 1.0        # an IPU this long counts as holding the floor (history features)


EXCLUSIONS = ("short_pre", "overlap_pre", "no_pause")          # the IPU end is not an event at all
STATUSES = ("ok", "no_next", "long_gap", "short_next", "overlap_next")  # event kept; label clean only if "ok"


def pause_events(ipus: pd.DataFrame, cfg: EventConfig = EventConfig()) -> tuple[pd.DataFrame, dict[str, int]]:
    """Events of one meeting, plus counts of the IPU ends that were not eligible.

    ``ipus``: columns meeting, speaker, start, end (one meeting, output of ``bridge``).
    """
    tl = Timeline(ipus, floor_min_s=cfg.floor_min_s)
    counts = {"ipus": len(ipus), **{k: 0 for k in EXCLUSIONS}, "events": 0}
    rows = []
    for u in ipus.itertuples():
        S, t_off = u.speaker, float(u.end)
        if tl.speech(S, t_off - cfg.pre_window_s, t_off) < cfg.min_pre_speech_s - EPS:
            counts["short_pre"] += 1
            continue
        if tl.others_speech(S, t_off - cfg.solo_pre_s, t_off) > EPS:
            counts["overlap_pre"] += 1
            continue
        tau = t_off + cfg.min_pause_s
        if tl.any_speech(t_off, tau) > EPS:
            counts["no_pause"] += 1
            continue
        counts["events"] += 1

        # --- what happens next (labels) ---------------------------------------
        t_on, starters = tl.next_onsets(tau)
        if not starters:
            status, nxt, gap, loose = "no_next", None, math.nan, None
        else:
            others = [o for o in starters if o != S]
            nxt = others[0] if others else S
            gap = t_on - t_off
            loose = "shift" if others else "hold"
            if gap > cfg.max_gap_s + EPS:
                status = "long_gap"
            elif tl.speech(nxt, t_on, t_on + cfg.post_window_s) < cfg.min_post_speech_s - EPS:
                status = "short_next"
            elif len(starters) > 1 or tl.others_speech(nxt, t_on, t_on + cfg.solo_post_s) > EPS:
                status = "overlap_next"
            else:
                status = "ok"
        label = loose if status == "ok" else None

        # --- floor history (features; nothing after t_off is used) --------------
        other_floor = {o: tl.last_end(o, t_off, floor_only=True) for o in tl.speakers if o != S}
        prev_floor, last_other = None, -math.inf
        for o, t in other_floor.items():
            if t > last_other:
                prev_floor, last_other = o, t
        turn_start = last_other if math.isfinite(last_other) else 0.0
        window = tl.any_speech(tau - 60.0, tau)
        own_ends = tl._e[S]
        n_ipus_turn = int(np.sum((own_ends > turn_start + EPS) & (own_ends <= t_off + EPS)))
        rows.append({
            "meeting": tl.meeting, "speaker": S, "ipu_start": float(u.start), "t_off": t_off, "t_decision": tau,
            "next_speaker": nxt, "t_on": t_on, "gap_s": gap, "loose_label": loose, "status": status, "label": label,
            "n_participants": len(tl.speakers),
            "prev_floor": prev_floor, "turn_start": turn_start,
            "ipu_dur_s": t_off - float(u.start),
            "pre_speech_s": tl.speech(S, t_off - cfg.pre_window_s, t_off),
            "since_other_floor_s": t_off - turn_start,
            "turn_speech_s": tl.speech(S, turn_start, t_off),
            "pauses_in_turn": max(n_ipus_turn - 1, 0),
            "own_share_60": tl.speech(S, tau - 60.0, tau) / window if window > EPS else math.nan,
            "others_speech_10_s": tl.others_speech(S, tau - 10.0, tau),
            "n_active_60": sum(tl.speech(o, tau - 60.0, tau) > EPS for o in tl.speakers),
            "t_min": t_off / 60.0,
        })
    return pd.DataFrame(rows), counts


def all_events(ipus: pd.DataFrame, cfg: EventConfig = EventConfig()) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Timeline]]:
    """Events for every meeting in ``ipus``. Returns (events, per-meeting counts, timelines)."""
    events, counts, timelines = [], [], {}
    for meeting, g in ipus.groupby("meeting", sort=True):
        ev, c = pause_events(g, cfg)
        timelines[meeting] = Timeline(g, floor_min_s=cfg.floor_min_s)
        events.append(ev)
        counts.append({"meeting": meeting, **c})
    events = pd.concat([e for e in events if len(e)], ignore_index=True)
    events.insert(0, "event_id", [f"{m}_{i:05d}" for m, i in zip(events.meeting, events.groupby("meeting").cumcount())])
    return events, pd.DataFrame(counts), timelines


def candidate_table(events: pd.DataFrame, timelines: dict[str, Timeline], cap_s: float = 600.0) -> pd.DataFrame:
    """Task B: one row per (clean shift event, listener) with the floor history of that listener.

    The listener who actually takes the floor has ``is_next`` = 1.
    """
    rows = []
    shifts = events[(events.status == "ok") & (events.label == "shift")]
    for ev in shifts.itertuples():
        tl = timelines[ev.meeting]
        t, tau = ev.t_off, ev.t_decision
        tot60, tot300, tot_all = (tl.any_speech(tau - w, tau) for w in (60.0, 300.0, tau))
        per = []
        for L in tl.speakers:
            if L == ev.speaker:
                continue
            voice, floor = tl.last_end(L, t), tl.last_end(L, t, floor_only=True)
            per.append({
                "event_id": ev.event_id, "meeting": ev.meeting, "candidate": L, "is_next": int(L == ev.next_speaker),
                "since_voice_s": t - voice if math.isfinite(voice) else math.nan,
                "since_floor_s": t - floor if math.isfinite(floor) else math.nan,
                "share_60": tl.speech(L, tau - 60.0, tau) / tot60 if tot60 > EPS else 0.0,
                "share_300": tl.speech(L, tau - 300.0, tau) / tot300 if tot300 > EPS else 0.0,
                "share_all": tl.speech(L, 0.0, tau) / tot_all if tot_all > EPS else 0.0,
                "speech_10_s": tl.speech(L, tau - 10.0, tau),
                "speech_in_turn_s": tl.speech(L, ev.turn_start, t),
            })
        df = pd.DataFrame(per)
        df["voice_rank"] = df.since_voice_s.rank(method="min", na_option="bottom")
        df["floor_rank"] = df.since_floor_s.rank(method="min", na_option="bottom")
        df["never_spoke"] = df.since_voice_s.isna().astype(int)
        df["since_voice_s"] = df.since_voice_s.fillna(cap_s).clip(upper=cap_s)
        df["since_floor_s"] = df.since_floor_s.fillna(cap_s).clip(upper=cap_s)
        rows.append(df)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
