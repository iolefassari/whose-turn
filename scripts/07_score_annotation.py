"""Score the pause detector against the manual annotation (PROTOCOL.md, section 3).

Reads the annotated TextGrids and manifest.csv from --annotation and the detector's pauses (pauses.csv from
scripts/05_detect_pauses.py). Writes to --out:
  pauses_scored.csv   every scored pause from either side: confirmed or not, length, matched pair, errors
  edges.csv           speech onsets and offsets at the edges of reference units
  scores.csv          precision, recall, start and end errors (median and 90th percentile) with the counts
                      behind them, 95% intervals (clips resampled), and the criterion
"""
import argparse
from pathlib import Path

import pandas as pd

from whoseturn.annotation import ValidationConfig, criterion_met, read_annotations, score_clips, summarise
from whoseturn.pauses import PauseConfig


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--annotation", default="runs/pilot/annotation")
    ap.add_argument("--pauses", default="runs/pilot/pauses.csv")
    ap.add_argument("--out", default="runs/pilot/validation")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = ValidationConfig()

    manifest = pd.read_csv(Path(args.annotation) / "manifest.csv")
    annotated, missing = read_annotations(manifest, args.annotation)
    if missing:
        print(f"no TextGrid for {len(missing)} clip(s): {', '.join(missing)}; they are left out")
        manifest = manifest[~manifest.clip_id.isin(missing)]
    detected = pd.read_csv(args.pauses)
    pauses, edges = score_clips(manifest, annotated, detected, cfg, PauseConfig().min_pause_s)
    summary = summarise(pauses, edges, cfg, clip_ids=manifest.clip_id)
    pauses.to_csv(out / "pauses_scored.csv", index=False)
    edges.to_csv(out / "edges.csv", index=False)
    summary.to_csv(out / "scores.csv", index=False)

    pd.set_option("display.width", 160)
    print(summary.to_string(index=False))
    print()
    print("criterion met" if criterion_met(summary) else
          "criterion NOT met: see PROTOCOL.md section 3 (one revision, then a fresh sample)")


if __name__ == "__main__":
    main()
