"""Export a sample of single-speaker stretches for manual pause annotation in Praat.

The sample is drawn from the reference timing alone (stretches in which one person, and nobody else, is
talking; PROTOCOL.md section 3), so it does not depend on what the detector found. For each clip the script
writes the audio and an empty TextGrid with one tier, "pause". The detector's output is not included: the
annotation is blind.

Writes to <run>/annotation/:
  clipNN.wav, clipNN.TextGrid   one pair per clip
  manifest.csv                  where each clip comes from (meeting, speaker, start and end in the meeting)
  README.txt                    the annotation rules
  annotate.praat                a Praat script that opens the clips one after the other

A second, fresh sample (needed only if the detector is revised after the first one) is drawn with
--seed 1 --exclude <first manifest.csv> --out-name annotation2.
"""
import argparse
from dataclasses import replace
from pathlib import Path

import pandas as pd
import soundfile as sf

from whoseturn.annotation import (ANNOTATION_PRAAT_SCRIPT, ANNOTATION_RULES, TIER, ValidationConfig, sample_stretches,
                                  solo_stretches, write_textgrid)
from whoseturn.audio import PILOT, audio_path
from whoseturn.events import EventConfig
from whoseturn.intervals import bridge
from whoseturn.pauses import PauseConfig
from whoseturn.references import load_references


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--setup", default="data/ami_setup")
    ap.add_argument("--audio", default="audio")
    ap.add_argument("--run", default="runs/pilot")
    ap.add_argument("--out-name", default="annotation")
    ap.add_argument("--meetings", nargs="*", default=list(PILOT))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--exclude", default=None, help="manifest.csv of an earlier sample")
    ap.add_argument("--per-speaker", type=int, default=None)
    ap.add_argument("--min-s", type=float, default=None)
    args = ap.parse_args()
    cfg = ValidationConfig()
    if args.per_speaker is not None:
        cfg = replace(cfg, per_speaker=args.per_speaker)
    if args.min_s is not None:
        cfg = replace(cfg, min_clip_s=args.min_s)

    seg = load_references(args.setup)
    seg = seg[seg.meeting.isin(args.meetings)]
    stretches = solo_stretches(bridge(seg, EventConfig().bridge_s), PauseConfig().guard_s)
    exclude = pd.read_csv(args.exclude) if args.exclude else None
    sample = sample_stretches(stretches, cfg, seed=args.seed, exclude=exclude)
    if sample.empty:
        raise SystemExit("no stretch is long enough")

    out = Path(args.run) / args.out_name
    out.mkdir(parents=True, exist_ok=True)
    for c in sample.itertuples():
        path = audio_path(args.audio, c.meeting)
        sr = sf.info(str(path)).samplerate
        wav, _ = sf.read(str(path), start=int(round(c.start * sr)), stop=int(round(c.end * sr)), dtype="float32")
        sf.write(out / f"{c.clip_id}.wav", wav, sr, subtype="PCM_16")
        write_textgrid(out / f"{c.clip_id}.TextGrid", round(len(wav) / sr, 6), {TIER: []})
    sample.to_csv(out / "manifest.csv", index=False)
    (out / "README.txt").write_text(ANNOTATION_RULES, encoding="utf-8")
    (out / "annotate.praat").write_text(ANNOTATION_PRAAT_SCRIPT, encoding="utf-8")
    print(f"{len(sample)} clips from {sample.speaker.nunique()} speakers, {sample.dur_s.sum() / 60:.1f} minutes "
          f"of speech -> {out}")


if __name__ == "__main__":
    main()
