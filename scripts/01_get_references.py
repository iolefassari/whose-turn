"""Fetch the AMI reference speech timing (text only, a few MB) at a pinned commit."""
import argparse

from whoseturn.references import SETUP_COMMIT, fetch_setup, load_durations, load_references, meeting_table


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="data/ami_setup")
    args = ap.parse_args()
    path = fetch_setup(args.out)
    seg = load_references(path)
    mt = meeting_table(seg, load_durations(path))
    print(f"references at {path} (commit {SETUP_COMMIT[:8]})")
    print(f"{len(mt)} meetings, {mt.duration_s.sum() / 3600:.1f} h, {seg.speaker.nunique()} speakers, "
          f"{len(seg)} speech segments")


if __name__ == "__main__":
    main()
