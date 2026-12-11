"""Task B without audio: when the floor changes hands, who takes it?

Events are the clean shifts of the reference timing in four-party development
meetings (a shift does not depend on the short pauses that the reference hides).
Every system sees only who spoke when, up to the pause. Scores are top-1 accuracy
with a bootstrap interval that resamples speaker-disjoint groups of meetings.

Writes results/v0/next_speaker_baselines.csv and fig_next_speaker_baselines.png.
"""
import argparse
from pathlib import Path

import pandas as pd

from whoseturn import baselines as B
from whoseturn.events import EventConfig, all_events, candidate_table
from whoseturn.intervals import bridge
from whoseturn.plotting import INK, INK_2, SERIES, SURFACE, figure_title, hbar, plt, reference_line, style
from whoseturn.references import load_durations, load_references, meeting_table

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
    keep = mt[mt.split.isin(DEVELOPMENT) & (mt.n_speakers == 4)]
    events, _, timelines = all_events(bridge(seg[seg.meeting.isin(keep.meeting)], cfg.bridge_s), cfg)
    cands = candidate_table(events, timelines).merge(mt[["meeting", "group"]], on="meeting")
    cands = B.add_ranker_features(cands)
    group = cands.drop_duplicates("event_id").set_index("event_id").group
    n_events, n_groups = cands.event_id.nunique(), cands.group.nunique()
    print(f"{n_events} clean shifts in {len(keep)} four-party development meetings, {n_groups} speaker-disjoint groups")

    systems = {
        "chance (3 listeners)": pd.Series(0.0, index=cands.index),
        "most talkative so far": cands.share_all,
        "previous floor holder": -cands.floor_rank,
        "most talkative, last 60 s": cands.share_60,
        "last voice heard": -cands.voice_rank,
    }
    credit = {name: B.rule_credit(cands, score) for name, score in systems.items()}
    credit["logistic ranker on floor history"] = B.ranker_cv_credit(cands, B.RANKER_FEATURES, cands.group)

    rows = []
    for name, c in credit.items():
        mean, lo, hi = B.group_bootstrap_ci(c, group.reindex(c.index))
        rows.append({"system": name, "top1": mean, "ci_low": lo, "ci_high": hi, "n_events": n_events,
                     "n_groups": n_groups, "trained": name.startswith("logistic")})
    table = pd.DataFrame(rows)
    best_rule = table[~table.trained].sort_values("top1").iloc[-1].system
    ranker = credit["logistic ranker on floor history"]
    d, dlo, dhi = B.paired_group_bootstrap(ranker, credit[best_rule].reindex(ranker.index), group.reindex(ranker.index))
    table.attrs["note"] = f"ranker minus '{best_rule}': {d:+.3f} [{dlo:+.3f}, {dhi:+.3f}]"
    table.round(4).to_csv(out / "next_speaker_baselines.csv", index=False)
    print(table.round(3).to_string(index=False))
    print(table.attrs["note"])
    (out / "next_speaker_baselines_note.txt").write_text(table.attrs["note"] + "\n", encoding="utf-8")

    # --- figure: one hue, value at the tip, chance as a named reference line ----------
    style()
    t = table[table.system != "chance (3 listeners)"].sort_values("top1").reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(7.6, 3.5))
    fig.subplots_adjust(left=0.33, right=0.97, top=0.74, bottom=0.15)
    ax.set_xlim(0, 0.75)
    ax.set_ylim(-0.6, len(t) - 0.1)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax.spines["bottom"].set_visible(False)
    ax.spines["left"].set_visible(True)
    fig.canvas.draw()
    for i, r in t.iterrows():
        hbar(ax, i, r.top1, height=0.46, color=SERIES[0])
        ax.plot([r.ci_low, r.ci_high], [i, i], color=SURFACE, linewidth=3.0, solid_capstyle="butt", zorder=3)
        ax.plot([r.ci_low, r.ci_high], [i, i], color=INK, linewidth=1.0, solid_capstyle="butt", zorder=4)
        ax.annotate(f"{r.top1:.2f}", xy=(r.ci_high, i), xytext=(6, 0), textcoords="offset points", va="center",
                    ha="left", fontsize=9, color=INK)
    ax.set_yticks(range(len(t)))
    ax.set_yticklabels(t.system, fontsize=9, color=INK)
    ax.set_xlabel("top-1 accuracy (line: 95% interval over groups of speakers)", color=INK_2)
    ax.tick_params(axis="x", labelsize=8.5)
    reference_line(ax, 1 / 3, "chance 0.33", at=0.995)
    figure_title(fig, "Who takes the floor next? What bookkeeping alone predicts",
                 f"{n_events:,} floor transfers after a pause in four-party AMI meetings (development set, reference timing).\n"
                 f"No audio: each system only knows who spoke when. The ranker is tested on speakers it has not seen.")
    fig.savefig(out / "fig_next_speaker_baselines.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
