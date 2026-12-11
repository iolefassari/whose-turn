"""Pause detection on a synthetic meeting where every silence is known."""
import numpy as np
import pandas as pd
import pytest

from synthetic import SR, build_meeting, voice
from whoseturn.events import all_events
from whoseturn.intervals import bridge
from whoseturn.pauses import PauseConfig, frame_db, refine_meeting, sample_for_listening


@pytest.fixture(scope="module")
def meeting():
    return build_meeting()


def test_frames():
    db = frame_db(np.zeros(SR, dtype=np.float32), SR)
    assert len(db) == 100 and np.all(db < -100)


def test_pauses_are_found_where_they_are(meeting):
    wav, reference = meeting
    refined, pauses, diag = refine_meeting(reference, frame_db(wav, SR))
    internal = pauses[pauses.kind == "internal"]
    a = internal[internal.speaker == "A"]
    assert len(a) == 1                                              # the 0.1 s silence is not a pause
    assert a.start.iloc[0] == pytest.approx(3.0, abs=0.02) and a.dur_s.iloc[0] == pytest.approx(0.3, abs=0.03)
    b = internal[internal.speaker == "B"]
    assert len(b) == 1                                              # the pause that A talks through is not counted,
    assert b.start.iloc[0] == pytest.approx(14.0, abs=0.02)         # the one with a click inside is one pause, not two
    assert b.dur_s.iloc[0] == pytest.approx(0.3, abs=0.03)
    trail = pauses[(pauses.kind == "trail") & (pauses.speaker == "A")]
    assert trail.start.iloc[0] == pytest.approx(6.0, abs=0.02)      # the late reference boundary is trimmed
    pieces = refined[(refined.speaker == "A") & (refined.ref_start == 1.0)]
    assert [round(x, 1) for x in pieces.start] == [1.0, 3.3] and [round(x, 1) for x in pieces.end] == [3.0, 6.0]
    d = diag.set_index("speaker")
    assert d.speech_level_db["A"] == pytest.approx(-20, abs=3) and d.background_db["A"] == pytest.approx(-62, abs=3)
    assert not d.threshold_from_background.any()


def test_recovered_pause_becomes_a_hold_event(meeting):
    wav, reference = meeting
    before, _, _ = all_events(bridge(reference, 0.2))
    refined, _, _ = refine_meeting(reference, frame_db(wav, SR))
    after, _, _ = all_events(bridge(refined, 0.2))
    assert not ((before.speaker == "A") & (before.label == "hold")).any()    # invisible in the reference
    hold = after[(after.speaker == "A") & (after.label == "hold")]
    assert len(hold) == 1 and hold.t_off.iloc[0] == pytest.approx(3.0, abs=0.02)
    assert hold.gap_s.iloc[0] == pytest.approx(0.3, abs=0.03)


def test_threshold_respects_a_noisy_background():
    rng = np.random.default_rng(1)
    wav = (rng.standard_normal(10 * SR) * 10 ** (-30 / 20)).astype(np.float32)          # loud background: -30 dB
    for t0, t1 in [(1.0, 3.0), (3.4, 6.0)]:
        i, x = voice(t0, t1, 150, level_db=-18)
        wav[i:i + len(x)] += x
    reference = pd.DataFrame([("M", "A", 1.0, 6.0), ("M", "B", 8.0, 8.5)], columns=["meeting", "speaker", "start", "end"])
    _, pauses, diag = refine_meeting(reference, frame_db(wav, SR))
    assert diag.set_index("speaker").threshold_from_background["A"]                    # level - 25 dB would be below the noise
    assert len(pauses[(pauses.kind == "internal") & (pauses.speaker == "A")]) == 1


def test_listening_sample_is_stratified():
    p = pd.DataFrame({"kind": "internal", "dur_s": np.r_[np.full(10, 0.25), np.full(10, 0.5), np.full(2, 1.2)],
                      "start": np.arange(22.0)})
    s = sample_for_listening(p, per_bin=4)
    assert s.length.value_counts().to_dict() == {"short (0.2-0.35 s)": 4, "medium (0.35-0.7 s)": 4, "long (0.7 s or more)": 2}
    assert PauseConfig().min_pause_s == 0.2


def test_listening_sample_leaves_out_the_annotation_clips():
    rows = [("M", "A", 10.0 * i, 10.0 * i + d, "internal", d) for i, d in enumerate([0.25, 0.3, 0.5, 0.6, 0.9, 1.2] * 3)]
    pauses = pd.DataFrame(rows, columns=["meeting", "speaker", "start", "end", "kind", "dur_s"])
    clips = pd.DataFrame([("M", 0.0, 60.0)], columns=["meeting", "start", "end"])     # the first six pauses
    sample = sample_for_listening(pauses, per_bin=2, seed=0, exclude=clips)
    assert len(sample) == 6 and (sample.start >= 60.0).all()
