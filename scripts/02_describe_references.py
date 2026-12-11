"""What the AMI reference timing can and cannot tell us (text only, no audio).

Writes to results/v0/:
  meetings.csv             one row per meeting: split, speaker-disjoint group, site, length
  partition.csv            official split: meetings, groups, hours; speakers shared across splits
  same_speaker_pauses.csv  how long the silences between one speaker's own segments are
  floor_transfers.csv      gaps and overlaps when the floor changes hands
  reference_events.csv     pause events and labels as the reference alone would give them
  fig_reference_timing.png

The official test meetings are left out of every statistic: they are opened once,
for the final evaluation (PROTOCOL.md).
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from whoseturn.events import EventConfig, all_events
from whoseturn.intervals import bridge
from whoseturn.plotting import INK_2, MUTED, SERIES, plt, reference_line, style, titled
from whoseturn.references import load_durations, load_references, meeting_table
from whoseturn.stats import floor_transfer_offsets, same_speaker_gaps, share_table

DEVELOPMENT = ("train", "dev")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--setup", default="data/ami_setup")
    ap.add_argument("--out", default="results/v0")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = EventConfig()

    seg = load_references(args.setup)
    mt = meeting_table(seg, load_durations(args.setup))
    mt.to_csv(out / "meetings.csv", index=False)

    # --- official partition: is it speaker-disjoint? -------------------------------
    speakers = seg.groupby("split").speaker.apply(set)
    part = mt.groupby("split").agg(meetings=("meeting", "size"), groups=("group", "nunique"),
                                   hours=("duration_s", lambda s: s.sum() / 3600)).reindex(["train", "dev", "test"])
    part["speakers"] = [len(speakers[s]) for s in part.index]
    part["speakers_shared_with_other_splits"] = [
        len(speakers[s] & set().union(*(speakers[o] for o in part.index if o != s))) for s in part.index]
    part.round(1).to_csv(out / "partition.csv")
    print(part.round(1).to_string(), "\n")

    dev_meetings = set(mt[mt.split.isin(DEVELOPMENT)].meeting)
    seg = seg[seg.meeting.isin(dev_meetings)]

    # --- 1. within-speaker silences that the reference shows ------------------------
    gaps = same_speaker_gaps(seg)
    pauses = share_table(gaps, [0.2, 0.5, 1.0, 2.0], ["< 0.2 s", "0.2 to 0.5 s", "0.5 to 1 s", "1 to 2 s", "2 s or more"])
    pauses.index.name = "silence between one speaker's consecutive segments"
    pauses.round(4).to_csv(out / "same_speaker_pauses.csv")
    print(pauses.round(4).to_string(), "\n")

    # --- 2. gaps and overlaps when the floor changes hands -------------------------
    ipus = bridge(seg, cfg.bridge_s)
    fto = floor_transfer_offsets(ipus, cfg.floor_min_s)
    transfers = share_table(fto.fto_s, [0.0, 0.2, 1.0],
                            ["overlap (onset before the previous speaker stops)", "gap under 0.2 s",
                             "gap of 0.2 to 1 s", "gap of 1 s or more"])
    transfers.index.name = "floor transfer"
    transfers.loc["median offset (s)", "n"] = fto.fto_s.median()
    transfers.round(4).to_csv(out / "floor_transfers.csv")
    print(transfers.round(4).to_string(), "\n")

    # --- 3. pause events as the reference alone gives them --------------------------
    events, counts, _ = all_events(ipus, cfg)
    total = counts.drop(columns="meeting").sum()
    rows = [("IPU ends", int(total.ipus)),
            ("  not an event: under 1 s of speech in the last 2 s", int(total.short_pre)),
            ("  not an event: someone else speaking in the last second", int(total.overlap_pre)),
            ("  not an event: no 0.2 s of silence from everyone", int(total.no_pause)),
            ("pause events", int(total.events))]
    status = events.status.value_counts()
    rows += [("  no clean label: next speech after more than 3 s", int(status.get("long_gap", 0) + status.get("no_next", 0))),
             ("  no clean label: next speaker says under 1 s in 2 s", int(status.get("short_next", 0))),
             ("  no clean label: overlap in the first second", int(status.get("overlap_next", 0)))]
    ok = events[events.status == "ok"]
    for lab in ("hold", "shift"):
        g = ok[ok.label == lab].gap_s
        rows.append((f"clean {lab}", len(g)))
        rows.append((f"  {lab}: median silence (s)", round(float(g.median()), 2)))
        rows.append((f"  {lab}: share with silence under 1 s", round(float((g < 1.0).mean()), 3)))
    ref = pd.DataFrame(rows, columns=["quantity", "value"])
    ref.to_csv(out / "reference_events.csv", index=False)
    print(ref.to_string(index=False))

    # --- figure -----------------------------------------------------------------------
    # times lie on a 10 ms grid: bin edges are shifted by half a step so no value sits on an edge
    style()
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.6, 3.9))
    fig.subplots_adjust(left=0.07, right=0.985, top=0.80, bottom=0.15, wspace=0.22)
    a.hist(gaps[gaps < 2.995], bins=np.arange(-0.005, 3.0, 0.1), color=SERIES[0], rwidth=0.82)
    a.set_xlim(0, 3)
    a.set_xlabel("silence (s)")
    a.set_ylabel("number of silences")
    titled(a, "Silences inside one speaker's talk",
           f"Reference timing, {len(dev_meetings)} development meetings: only {pauses.share.iloc[:3].sum():.1%} of the "
           f"silences\nbetween a speaker's own segments are shorter than 1 s")
    reference_line(a, 0.2, "0.2 s: the pause a robot could act on", at=0.99)

    bins = np.arange(-2.005, 3.0, 0.1)
    v = fto.fto_s[(fto.fto_s >= -2.005) & (fto.fto_s < 2.995)]
    b.hist(v[v < 0.195], bins=bins, color=MUTED, rwidth=0.82)
    b.hist(v[v >= 0.195], bins=bins, color=SERIES[0], rwidth=0.82)
    b.set_xlim(-2, 3)
    b.set_xlabel("gap (+) or overlap (\u2212) between the two speakers (s)")
    b.set_ylabel("number of floor transfers")
    visible = float((fto.fto_s >= 0.195).mean())
    titled(b, "When the floor changes hands",
           f"{len(fto):,} floor transfers: {visible:.0%} follow a silence of at least 0.2 s (blue);\n"
           f"the rest overlap or come too soon for a pause-based decision (grey)")
    reference_line(b, 0.2, "0.2 s", at=0.99)
    for ax in (a, b):
        ax.tick_params(axis="both", labelsize=8.5)
        ax.xaxis.label.set_color(INK_2)
    fig.savefig(out / "fig_reference_timing.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
