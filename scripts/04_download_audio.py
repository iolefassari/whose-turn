"""Get the headset mix of some AMI meetings (about 2 MB per minute of meeting).

By default the files come from the copy of the corpus on Hugging Face (diarizers-community/ami), where each
meeting is identified against the reference timing, and the Edinburgh mirror is tried for anything still missing.
Each file is then checked against the length that the reference gives for that meeting: a truncated or wrongly
formatted file stops the script instead of being used silently.
"""
import argparse

import soundfile as sf

from whoseturn.audio import PILOT, audio_path, download, fetch_from_hf
from whoseturn.references import load_durations, load_references


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--setup", default="data/ami_setup")
    ap.add_argument("--audio", default="audio")
    ap.add_argument("--meetings", nargs="*", default=list(PILOT), help="meeting ids (default: the four pilot meetings)")
    ap.add_argument("--source", choices=["auto", "hf", "edinburgh"], default="auto",
                    help="auto: the Hugging Face copy first, then the Edinburgh mirror for anything still missing")
    args = ap.parse_args()
    expected = load_durations(args.setup)

    missing = [m for m in args.meetings if not audio_path(args.audio, m).exists()]
    if missing and args.source in ("auto", "hf"):
        reference = load_references(args.setup)
        split_of = reference.drop_duplicates("meeting").set_index("meeting").split.to_dict()
        try:
            fetch_from_hf({m: split_of[m] for m in missing}, args.audio, reference, expected)
        except Exception as e:                       # no network, a missing package, a changed repository
            if args.source == "hf":
                raise
            print(f"the Hugging Face copy could not be used ({type(e).__name__}: {e}); trying the Edinburgh mirror")

    problems = 0
    for m in args.meetings:
        if args.source == "hf" and not audio_path(args.audio, m).exists():
            print(f"{m}: not found in the Hugging Face copy")
            problems += 1
            continue
        path = download(m, args.audio)               # returns at once if the file is already there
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
        raise SystemExit(f"{problems} file(s) missing, too short or not 16 kHz mono: delete them from {args.audio} "
                         "and run again")


if __name__ == "__main__":
    main()
