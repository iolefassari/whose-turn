"""The audio step end to end, offline: a tiny fake corpus in the layout of the real references."""
import runpy
import sys
from pathlib import Path

import pandas as pd
import soundfile as sf

from synthetic import SR, build_meeting
from whoseturn.annotation import TIER, read_textgrid, write_textgrid

ROOT = Path(__file__).resolve().parents[1]


def run_script(name, *args):
    old = sys.argv
    sys.argv = [name, *args]
    try:
        runpy.run_path(str(ROOT / "scripts" / name), run_name="__main__")
    finally:
        sys.argv = old


def fake_corpus(tmp_path):
    setup, audio = tmp_path / "setup", tmp_path / "audio"
    audio.mkdir()
    for split, meeting, a, b in [("train", "XS0001a", "S1", "S2"), ("dev", "XS0002a", "S3", "S4"),
                                 ("test", "XS0003a", "S5", "S6")]:
        wav, ref = build_meeting(meeting, a, b)
        (setup / "only_words" / "rttms" / split).mkdir(parents=True)
        (setup / "uems" / split).mkdir(parents=True)
        with open(setup / "only_words" / "rttms" / split / f"{meeting}.rttm", "w") as f:
            for r in ref.itertuples():
                f.write(f"SPEAKER {meeting} 1 {r.start} {round(r.end - r.start, 3)} <NA> <NA> {r.speaker} <NA> <NA>\n")
        (setup / "uems" / split / f"{meeting}.uem").write_text(f"{meeting} 1 0.000 {len(wav) / SR:.3f}\n")
        sf.write(audio / f"{meeting}.Mix-Headset.wav", wav, SR, subtype="PCM_16")
    return setup, audio


def test_download_check_and_pause_detection(tmp_path, capsys):
    setup, audio = fake_corpus(tmp_path)
    run = tmp_path / "run"
    run_script("04_download_audio.py", "--setup", str(setup), "--audio", str(audio), "--meetings", "XS0002a")
    assert "ok" in capsys.readouterr().out            # the file is already there and matches the reference length
    run_script("05_detect_pauses.py", "--setup", str(setup), "--audio", str(audio), "--run", str(run),
               "--meetings", "XS0001a", "XS0002a")
    for name in ["ipus.csv", "pauses.csv", "diagnostics.csv", "events.csv", "summary.csv", "fig_pauses.png"]:
        assert (run / name).exists(), name
    summary = pd.read_csv(run / "summary.csv", index_col=0)
    # per meeting the reference shows one hold (a 1 s silence); the audio adds the two short pauses
    assert summary.loc["clean holds", "reference only"] == 2
    assert summary.loc["clean holds", "with pauses from audio"] == 6
    assert summary.loc["holds: share with silence under 1 s", "reference only"] == 0
    assert summary.loc["holds: share with silence under 1 s", "with pauses from audio"] > 0.6
    assert summary.loc["pauses recovered", "with pauses from audio"] == 4
    events = pd.read_csv(run / "events.csv")
    assert set(events.meeting) == {"XS0001a", "XS0002a"}


def test_annotation_sample_and_scores(tmp_path, capsys):
    """Export clips for annotation, annotate them with the pauses built into the synthetic meeting, score."""
    setup, audio = fake_corpus(tmp_path)
    run = tmp_path / "run"
    run_script("05_detect_pauses.py", "--setup", str(setup), "--audio", str(audio), "--run", str(run),
               "--meetings", "XS0001a")
    run_script("06_annotation_sample.py", "--setup", str(setup), "--audio", str(audio), "--run", str(run),
               "--meetings", "XS0001a", "--per-speaker", "3", "--min-s", "1")
    folder = run / "annotation"
    manifest = pd.read_csv(folder / "manifest.csv")
    # S1 talks alone 1.0-6.2 s; S2 alone 8.0-9.85, 10.65-12.0 and 13.0-16.0 (S1 talks over the middle)
    assert manifest[["speaker", "start", "end"]].values.tolist() == [
        ["S1", 1.0, 6.2], ["S2", 8.0, 9.85], ["S2", 10.65, 12.0], ["S2", 13.0, 16.0]]
    assert (folder / "README.txt").exists()
    for c in manifest.itertuples():
        info = sf.info(str(folder / f"{c.clip_id}.wav"))
        assert abs(info.duration - c.dur_s) < 0.001
        assert read_textgrid(folder / f"{c.clip_id}.TextGrid") == {TIER: []}

    # the annotator's work, in clip time: the pauses that build_meeting put there
    marks = {"clip01": [(2.0, 2.3, "p"), (3.5, 3.6, "p"), (5.0, 5.2, "p")],   # 0.3 s pause, 0.1 s gap, late segment end
             "clip04": [(1.0, 1.3, "b")]}                                      # the pause with a click in it
    for c in manifest.itertuples():
        write_textgrid(folder / f"{c.clip_id}.TextGrid", c.dur_s, {TIER: marks.get(c.clip_id, [])})
    capsys.readouterr()
    run_script("07_score_annotation.py", "--annotation", str(folder), "--pauses", str(run / "pauses.csv"),
               "--out", str(run / "validation"))
    assert "criterion met" in capsys.readouterr().out
    scores = pd.read_csv(run / "validation" / "scores.csv").set_index("quantity")
    assert scores.loc["precision: detected pauses that are real", "value"] == 1.0
    assert scores.loc["recall: annotated pauses found", "value"] == 1.0
    assert scores.loc["recall: annotated pauses found", "n"] == 2
    edges = pd.read_csv(run / "validation" / "edges.csv")
    assert (edges.error_s.abs() <= 0.011).all()                 # the trimmed segment end lands on the annotated one
