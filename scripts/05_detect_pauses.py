"""Recover short pauses from the audio and rebuild the pause events of task A.

For each meeting: frame intensity of the headset mix, pauses inside the stretches
where the reference says one person is talking alone, refined inter-pausal units,
and pause events with hold/shift labels on the refined timeline.

Writes to <run>/:
  ipus.csv          refined inter-pausal units
  pauses.csv        every silence found: internal pauses and trimmed segment edges
  diagnostics.csv   per speaker: speech level, background level, threshold, seconds analysed
  events.csv        pause events on the refined timeline
  summary.csv       what the reference alone showed against what the audio shows
  fig_pauses.png
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator

from whoseturn.audio import PILOT, audio_path, read_wav
from whoseturn.events import EventConfig, all_events
from whoseturn.intervals import bridge
from whoseturn.pauses import PauseConfig, frame_db, refine_meeting
from whoseturn.plotting import SERIES, plt, reference_line, style, titled
from whoseturn.references import load_references


def clean_counts(events: pd.DataFrame) -> dict:
    ok = events[events.status == "ok"]
    out = {"pause events": len(events), "clean holds": int((ok.label == "hold").sum()),
           "clean shifts": int((ok.label == "shift").sum())}
    for lab in ("hold", "shift"):
        g = ok[ok.label == lab].gap_s
        out[f"{lab}s: median silence (s)"] = round(float(g.median()), 2) if len(g) else float("nan")
        out[f"{lab}s: share with silence under 1 s"] = round(float((g < 1.0).mean()), 3) if len(g) else float("nan")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--setup", default="data/ami_setup")
    ap.add_argument("--audio", default="audio")
    ap.add_argument("--run", default="runs/pilot")
    ap.add_argument("--meetings", nargs="*", default=list(PILOT))
    args = ap.parse_args()
    run = Path(args.run)
    run.mkdir(parents=True, exist_ok=True)
    ecfg, pcfg = EventConfig(), PauseConfig()

    seg = load_references(args.setup)
    seg = seg[seg.meeting.isin(args.meetings)]
    missing = [m for m in args.meetings if not audio_path(args.audio, m).exists()]
    if missing:
        raise SystemExit(f"no audio for {missing}: run scripts/04_download_audio.py first")
    reference = bridge(seg, ecfg.bridge_s)

    refined, pauses, diag = [], [], []
    for meeting, g in reference.groupby("meeting", sort=True):
        wav, sr = read_wav(audio_path(args.audio, meeting))
        r, p, d = refine_meeting(g, frame_db(wav, sr, pcfg), pcfg)
        refined.append(r)
        pauses.append(p)
        diag.append(d)
        print(f"{meeting}: {len(g)} reference segments -> {len(r)} inter-pausal units, "
              f"{int((p.kind == 'internal').sum())} pauses recovered")
    refined, pauses, diag = (pd.concat(x, ignore_index=True) for x in (refined, pauses, diag))
    refined.to_csv(run / "ipus.csv", index=False)
    pauses.to_csv(run / "pauses.csv", index=False)
    diag.round(2).to_csv(run / "diagnostics.csv", index=False)

    before, _, _ = all_events(reference, ecfg)
    after, _, _ = all_events(bridge(refined[["meeting", "speaker", "start", "end"]], ecfg.bridge_s), ecfg)
    after.to_csv(run / "events.csv", index=False)

    internal = pauses[pauses.kind == "internal"]
    solo_hours = diag.solo_s.sum() / 3600
    summary = pd.DataFrame({"reference only": clean_counts(before), "with pauses from audio": clean_counts(after)})
    extra = {
        "meetings": len(args.meetings),
        "hours of solo speech analysed": round(solo_hours, 2),
        "pauses recovered": len(internal),
        "pauses recovered per minute of solo speech": round(len(internal) / (solo_hours * 60), 1) if solo_hours else np.nan,
        "share of recovered pauses under 0.5 s": round(float((internal.dur_s < 0.5).mean()), 3) if len(internal) else np.nan,
        "share of recovered pauses under 1 s": round(float((internal.dur_s < 1.0).mean()), 3) if len(internal) else np.nan,
        "speakers whose threshold was set by the background": int(diag.threshold_from_background.sum()),
        "speakers": len(diag),
    }
    summary = pd.concat([summary, pd.DataFrame({"with pauses from audio": extra})])
    summary.index.name = "quantity"
    summary.to_csv(run / "summary.csv")
    print()
    print(summary.to_string())

    # --- figure: three small multiples on one time axis, one hue --------------------
    style()
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.7), sharex=True)
    fig.subplots_adjust(left=0.06, right=0.985, top=0.79, bottom=0.15, wspace=0.24)
    bins = np.arange(0.195, 3.0, 0.1)
    ok = after[after.status == "ok"]
    panels = [
        (internal.dur_s, "Pauses recovered from the audio",
         f"{len(internal):,} silences of 0.2 s or more inside one\nspeaker's talk, hidden in the reference"),
        (ok[ok.label == "hold"].gap_s, "Hold: the same speaker goes on",
         f"{int((ok.label == 'hold').sum()):,} clean holds on the refined timeline:\nhow long the speaker paused"),
        (ok[ok.label == "shift"].gap_s, "Shift: someone else takes over",
         f"{int((ok.label == 'shift').sum()):,} clean shifts on the refined timeline:\nhow long before the new speaker starts"),
    ]
    for ax, (values, title, subtitle) in zip(axes, panels):
        ax.hist(values[values < 2.995], bins=bins, color=SERIES[0], rwidth=0.82)
        ax.set_xlim(0, 3)
        ax.set_xlabel("silence (s)")
        ax.tick_params(axis="both", labelsize=8.5)
        ax.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))
        titled(ax, title, subtitle)
        reference_line(ax, 0.2, "0.2 s", at=0.99)
    axes[0].set_ylabel("count")
    fig.savefig(run / "fig_pauses.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
