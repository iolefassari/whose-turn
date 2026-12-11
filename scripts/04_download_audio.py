"""Download the headset mix of some AMI meetings (about 2 MB per minute of meeting).

Each file is checked against the length that the reference annotations give for
that meeting: a truncated or wrongly formatted file stops the script instead of
being used silently.
"""
import argparse

import soundfile as sf

from whoseturn.audio import PILOT, download
from whoseturn.references import load_durations


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--setup", default="data/ami_setup")
    ap.add_argument("--audio", default="audio")
    ap.add_argument("--meetings", nargs="*", default=list(PILOT), help="meeting ids (default: the four pilot meetings)")
    args = ap.parse_args()
    expected = load_durations(args.setup)
    problems = 0
    for m in args.meetings:
        path = download(m, args.audio)
        info = sf.info(str(path))
        seconds = info.frames / info.samplerate
        # a file shorter than the reference says it should be is a truncated download; a longer one is harmless
        ok = info.samplerate == 16_000 and info.channels == 1 and seconds > expected[m] - 2.0
        problems += not ok
        note = "ok" if ok else "CHECK THIS FILE"
        if ok and seconds > expected[m] + 2.0:
            note = f"ok ({seconds - expected[m]:.0f} s longer than the reference)"
        print(f"{m}: {path.stat().st_size / 1e6:6.1f} MB, {seconds / 60:5.1f} min, {info.samplerate} Hz"
              f"  (reference length {expected[m] / 60:5.1f} min)  {note}")
    if problems:
        raise SystemExit(f"{problems} file(s) are too short or not 16 kHz mono: delete them from {args.audio} and run again")


if __name__ == "__main__":
    main()
