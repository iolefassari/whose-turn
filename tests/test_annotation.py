"""The sample for manual annotation, Praat TextGrids, and scoring against a clip whose answers are known."""
import pandas as pd
import pytest

from whoseturn.annotation import (ValidationConfig, criterion_met, read_annotations, read_textgrid,
                                  sample_stretches, score_clips, solo_stretches, subtract, summarise,
                                  write_textgrid)


def test_subtract():
    assert subtract(0, 10, [(2, 3), (5, 6)]) == [(0, 2), (3, 5), (6, 10)]
    assert subtract(0, 10, [(-1, 1), (9, 11)]) == [(1, 9)]
    assert subtract(0, 10, [(-1, 11)]) == []


def test_solo_stretches_leave_a_guard_around_other_voices():
    ref = pd.DataFrame([("M", "A", 0.0, 10.0), ("M", "B", 4.0, 5.0), ("M", "B", 9.98, 12.0)],
                       columns=["meeting", "speaker", "start", "end"])
    st = solo_stretches(ref, guard_s=0.05)
    a = st[st.speaker == "A"][["start", "end", "ref_start", "ref_end"]].values.tolist()
    assert a == [[0.0, 3.95, 0.0, 10.0], [5.05, 9.93, 0.0, 10.0]]
    b = st[st.speaker == "B"][["start", "end"]].values.tolist()
    assert b == [[10.05, 12.0]]                     # B's first unit is entirely under A's voice


def test_sample_is_reproducible_bounded_and_can_exclude():
    rows = [("M", spk, 30.0 * i, 30.0 * i + d, 30.0 * i, 30.0 * i + d)
            for spk in "AB" for i, d in enumerate([3, 7, 9, 12, 26, 20, 15])]
    st = pd.DataFrame(rows, columns=["meeting", "speaker", "start", "end", "ref_start", "ref_end"])
    st["dur_s"] = st.end - st.start
    cfg = ValidationConfig(per_speaker=2, min_clip_s=6, max_clip_s=25)
    s1 = sample_stretches(st, cfg, seed=0)
    assert s1.equals(sample_stretches(st, cfg, seed=0))
    assert (s1.groupby("speaker").size() == 2).all()
    assert s1.dur_s.between(6, 25).all()
    assert list(s1.clip_id) == ["clip01", "clip02", "clip03", "clip04"]
    s2 = sample_stretches(st, cfg, seed=1, exclude=s1)
    overlap = s2.merge(s1, on=["meeting", "start"])
    assert overlap.empty


def test_textgrid_round_trip_and_the_formats_praat_writes(tmp_path):
    write_textgrid(tmp_path / "a.TextGrid", 3.0, {"pause": [(0.5, 0.8, "p"), (1.2, 1.5, 'say "b"')]})
    assert read_textgrid(tmp_path / "a.TextGrid") == {"pause": [(0.5, 0.8, "p"), (1.2, 1.5, 'say "b"')]}

    short = ('File type = "ooTextFile"\nObject class = "TextGrid"\n\n0\n2\n<exists>\n2\n'
             '"TextTier"\n"marks"\n0\n2\n1\n0.7\n"click"\n'
             '"IntervalTier"\n"pause"\n0\n2\n3\n0\n0.4\n""\n0.4\n0.9\n"b"\n0.9\n2\n""\n')
    (tmp_path / "short.TextGrid").write_text(short, encoding="utf-8")
    assert read_textgrid(tmp_path / "short.TextGrid") == {"pause": [(0.4, 0.9, "b")]}

    long_text = (tmp_path / "a.TextGrid").read_text(encoding="utf-8")
    (tmp_path / "utf16.TextGrid").write_bytes(long_text.encode("utf-16"))      # Praat's choice for non-ASCII text
    assert read_textgrid(tmp_path / "utf16.TextGrid") == read_textgrid(tmp_path / "a.TextGrid")


def known_clip():
    """One annotated clip, 100-110 s of meeting M, speaker A; its edges are the edges of a reference unit."""
    manifest = pd.DataFrame([("clip01", "M", "A", 100.0, 110.0, 100.0, 110.0, 10.0)],
                            columns=["clip_id", "meeting", "speaker", "start", "end", "ref_start", "ref_end", "dur_s"])
    annotated = pd.DataFrame([
        ("clip01", 100.0, 100.12, "p"),     # silence before the first word: an edge, not a pause
        ("clip01", 102.0, 102.3, "p"),      # found, boundaries 20 and 10 ms late
        ("clip01", 104.0, 104.6, "b"),      # found, but split in two around the breath
        ("clip01", 106.0, 106.25, "p"),     # missed: the detector's pause there covers too little of it
        ("clip01", 107.0, 107.15, "p"),     # shorter than 0.2 s: not scored
        ("clip01", 108.0, 108.4, "x"),      # cannot tell: the detector's pause in here is not scored
        ("clip01", 109.8, 110.0, "p"),      # silence after the last word: an edge
    ], columns=["clip_id", "start", "end", "label"])
    detected = pd.DataFrame([
        ("M", "A", 100.0, 100.1, "lead"), ("M", "A", 102.02, 102.31, "internal"),
        ("M", "A", 104.0, 104.25, "internal"), ("M", "A", 104.35, 104.6, "internal"),
        ("M", "A", 105.0, 105.3, "internal"),                                   # false pause
        ("M", "A", 106.2, 106.45, "internal"),                                  # overlaps 106.0-106.25 by 0.05 s
        ("M", "A", 108.1, 108.35, "internal"), ("M", "A", 109.85, 110.0, "trail"),
        ("M", "B", 102.0, 102.3, "internal"),                                   # another speaker: ignored
    ], columns=["meeting", "speaker", "start", "end", "kind"])
    return manifest, annotated, detected


def test_scores_on_a_known_clip():
    pauses, edges = score_clips(*known_clip())
    ann, det = pauses[pauses.side == "annotation"], pauses[pauses.side == "detector"]
    assert ann.start.tolist() == [102.0, 104.0, 106.0]
    assert ann.confirmed.tolist() == [True, True, False]
    assert ann.pair.tolist() == ["matched", "", "one to one, not matched"]
    assert det.start.tolist() == [102.02, 104.0, 104.35, 105.0, 106.2]
    assert det.confirmed.tolist() == [True, True, True, False, False]
    first = ann.iloc[0]
    assert first.start_error_s == pytest.approx(0.02) and first.end_error_s == pytest.approx(0.01)
    assert pd.isna(ann.iloc[1].start_error_s)                  # a split pause has no single partner
    assert pd.isna(ann.iloc[2].start_error_s)                  # overlapping, but not a match: no boundary error
    assert edges.set_index("edge").error_s.to_dict() == pytest.approx({"onset": -0.02, "offset": 0.05})

    s = summarise(pauses, edges, n_boot=0).set_index("quantity")
    precision = s.loc["precision: detected pauses that are real"]
    assert (precision.value, precision.hits, precision.n) == (0.6, 3, 5)
    assert s.loc["recall: annotated pauses found", "value"] == pytest.approx(0.667)
    assert s.loc["recall, pauses of 0.2-0.35 s", "value"] == 0.5
    assert s.loc["start error, median absolute (s)", "value"] == pytest.approx(0.02)
    assert s.loc["end error, median absolute (s)", "value"] == pytest.approx(0.01)
    assert s.loc["start error, 90th percentile absolute (s)", "n"] == 1
    assert s.loc["annotated pauses split by the detector", "value"] == 1
    assert s.loc["one-to-one overlaps that fail the matching rule", "value"] == 1
    assert s.loc["recall, pauses marked b (breath)", "value"] == 1.0
    assert s.loc["start error, median absolute (s)", "passed"] and s.loc["end error, median absolute (s)", "passed"]
    assert not criterion_met(s.reset_index())


def test_start_and_end_are_judged_separately():
    """A detector whose pauses end late fails on the end error even if the start is right."""
    manifest, annotated, _ = known_clip()
    late = pd.DataFrame([("M", "A", 102.0, 102.3 + 0.05, "internal"), ("M", "A", 104.0, 104.6 + 0.05, "internal")],
                        columns=["meeting", "speaker", "start", "end", "kind"])
    s = summarise(*score_clips(manifest, annotated, late), n_boot=0).set_index("quantity")
    assert s.loc["start error, median absolute (s)", "passed"]
    assert not s.loc["end error, median absolute (s)", "passed"]
    assert s.loc["end error, median absolute (s)", "value"] == pytest.approx(0.05)


def test_bootstrap_intervals_contain_the_estimate():
    manifest, annotated, detected = known_clip()
    many = []
    for k in range(6):                                            # six copies of the clip, shifted in time
        m = manifest.assign(clip_id=f"clip{k:02d}", start=manifest.start + 20 * k, end=manifest.end + 20 * k,
                            ref_start=manifest.ref_start + 20 * k, ref_end=manifest.ref_end + 20 * k)
        a = annotated.assign(clip_id=f"clip{k:02d}", start=annotated.start + 20 * k, end=annotated.end + 20 * k)
        d = detected.assign(start=detected.start + 20 * k, end=detected.end + 20 * k)
        many.append((m, a, d))
    m, a, d = (pd.concat(x, ignore_index=True) for x in zip(*many))
    pauses, edges = score_clips(m, a, d)
    s = summarise(pauses, edges, clip_ids=m.clip_id).set_index("quantity")
    row = s.loc["precision: detected pauses that are real"]
    assert row.low <= row.value <= row.high                       # identical clips: the interval is a point
    assert row.low == pytest.approx(0.6) and row.high == pytest.approx(0.6)
    err = s.loc["start error, median absolute (s)"]
    assert err.low == pytest.approx(0.02) and err.high == pytest.approx(0.02)


def test_unknown_labels_are_reported_not_scored(tmp_path):
    manifest = known_clip()[0]
    write_textgrid(tmp_path / "clip01.TextGrid", 10.0, {"pause": [(1.0, 1.3, "pp")]})
    with pytest.raises(ValueError, match="clip01"):
        read_annotations(manifest, tmp_path)
