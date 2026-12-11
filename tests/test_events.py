"""Hand-built timelines with known answers."""
import math

import pandas as pd
import pytest

from whoseturn.events import EventConfig, all_events, candidate_table, pause_events
from whoseturn.intervals import Timeline, bridge
from whoseturn.stats import floor_transfer_offsets


def table(rows, meeting="M"):
    return pd.DataFrame([(meeting, s, a, b) for s, a, b in rows], columns=["meeting", "speaker", "start", "end"])


def test_bridge_merges_only_short_gaps():
    ipus = bridge(table([("A", 0.0, 1.0), ("A", 1.1, 2.0), ("A", 2.2, 3.0), ("B", 0.5, 0.6)]), 0.2)
    a = ipus[ipus.speaker == "A"]
    assert list(zip(a.start, a.end)) == [(0.0, 2.0), (2.2, 3.0)]   # 0.1 s gap bridged, 0.2 s gap kept
    assert len(ipus[ipus.speaker == "B"]) == 1


def test_timeline_queries():
    tl = Timeline(table([("A", 0.0, 2.0), ("A", 3.0, 4.0), ("B", 1.5, 2.5), ("B", 6.0, 6.4)]))
    assert tl.speech("A", 1.0, 3.5) == pytest.approx(1.5)
    assert tl.speech("A", 2.0, 3.0) == 0.0
    assert tl.others_speech("A", 0.0, 10.0) == pytest.approx(1.4)
    assert tl.any_speech(1.5, 2.0) == pytest.approx(1.0)          # two people at once count twice
    assert tl.last_end("B", 5.0) == 2.5
    assert tl.last_end("B", 7.0, floor_only=True) == 2.5          # the 0.4 s token does not hold the floor
    assert tl.last_end("A", -1.0) == -math.inf
    assert tl.next_onsets(2.6) == (3.0, ["A"])


# A talks, pauses, goes on (hold); pauses again and B takes over (shift); B is followed by a
# short token from C (no clean label); then D and A start together (no clean label).
ROWS = [
    ("A", 0.0, 3.0), ("A", 3.5, 6.0),          # hold at t=3.0, silence 0.5 s
    ("B", 6.4, 9.0),                           # shift at t=6.0, silence 0.4 s
    ("C", 9.5, 9.8),                           # B's pause at 9.0 is followed by a 0.3 s token
    ("B", 10.5, 13.0),
    ("D", 13.6, 14.8), ("A", 13.6, 16.0),      # simultaneous start after B
    ("C", 20.0, 22.0),                         # more than 3 s after A stops at 16.0
]


def test_labels_on_a_known_timeline():
    ev, counts = pause_events(bridge(table(ROWS), 0.2))
    by_t = {round(r.t_off, 1): r for r in ev.itertuples()}
    assert (by_t[3.0].label, by_t[3.0].next_speaker, by_t[3.0].gap_s) == ("hold", "A", pytest.approx(0.5))
    assert (by_t[6.0].label, by_t[6.0].next_speaker, by_t[6.0].gap_s) == ("shift", "B", pytest.approx(0.4))
    assert by_t[9.0].status == "short_next" and pd.isna(by_t[9.0].label) and by_t[9.0].loose_label == "shift"
    assert by_t[13.0].status == "overlap_next"
    assert by_t[16.0].status == "long_gap"
    assert by_t[22.0].status == "no_next"
    assert 9.8 not in by_t and counts["short_pre"] >= 1              # C's token is too short to be an event
    assert counts["overlap_pre"] >= 1                                # D stops while A is still talking
    assert counts["events"] == len(ev)


def test_decision_uses_only_the_past():
    """Changing what happens after the decision time must not change any feature."""
    base = bridge(table(ROWS), 0.2)
    future = bridge(table(ROWS[:2] + [("C", 6.4, 9.0)] + ROWS[3:]), 0.2)   # someone else takes the floor at 6.4
    feature_cols = ["prev_floor", "turn_start", "ipu_dur_s", "pre_speech_s", "since_other_floor_s", "turn_speech_s",
                    "pauses_in_turn", "own_share_60", "others_speech_10_s", "n_active_60"]
    a = pause_events(base)[0].set_index("t_off").loc[6.0]
    b = pause_events(future)[0].set_index("t_off").loc[6.0]
    assert a.next_speaker == "B" and b.next_speaker == "C"
    assert a[feature_cols].equals(b[feature_cols])
    assert a.pauses_in_turn == 1 and a.turn_speech_s == pytest.approx(5.5)


def test_overlap_before_the_pause_is_not_an_event():
    ev, counts = pause_events(bridge(table([("A", 0.0, 3.0), ("B", 2.5, 2.8), ("A", 4.0, 6.0)]), 0.2))
    assert 3.0 not in set(ev.t_off) and counts["overlap_pre"] == 1


def test_candidates_and_previous_floor_holder():
    rows = [("B", 0.0, 2.0), ("C", 2.5, 2.8), ("A", 3.0, 6.0), ("B", 6.5, 8.0), ("D", 9.0, 9.2)]
    events, _, timelines = all_events(bridge(table(rows), 0.2))
    cands = candidate_table(events, timelines)
    ev = cands[cands.event_id == events[events.t_off == 6.0].event_id.iloc[0]].set_index("candidate")
    assert set(ev.index) == {"B", "C", "D"} and ev.is_next.to_dict() == {"B": 1, "C": 0, "D": 0}
    assert ev.floor_rank["B"] == 1 and ev.voice_rank["C"] == 1      # B held the floor last, C was heard last
    assert ev.never_spoke["D"] == 1 and ev.since_voice_s["C"] == pytest.approx(3.2)


def test_floor_transfer_offsets():
    rows = [("A", 0.0, 3.0), ("B", 3.4, 6.0),    # gap of 0.4 s
            ("C", 5.5, 8.0),                      # overlap of 0.5 s
            ("A", 6.5, 7.5),                      # inside C's talk: not a transfer
            ("C", 9.0, 11.0)]                     # same speaker goes on: not a transfer
    fto = floor_transfer_offsets(bridge(table(rows), 0.2))
    assert [round(x, 2) for x in fto.fto_s] == [0.4, -0.5]
    assert list(fto.to_speaker) == ["B", "C"]


def test_protocol_document_matches_the_code():
    """Every parameter quoted in PROTOCOL.md must equal the default in the code."""
    import re
    from dataclasses import asdict
    from pathlib import Path

    from whoseturn.annotation import ValidationConfig
    from whoseturn.pauses import PauseConfig

    defaults = {**asdict(EventConfig()), **asdict(PauseConfig()), **asdict(ValidationConfig())}
    text = Path("PROTOCOL.md").read_text(encoding="utf-8")
    quoted = re.findall(r"\| `(\w+)` \| ([0-9.]+)", text)
    assert len(quoted) >= 12
    for name, value in quoted:
        assert name in defaults, name
        assert float(value) == pytest.approx(float(defaults[name])), name
