"""Reference speech timing for the AMI Meeting Corpus: who spoke when.

Source: the diarization references of the BUT Speech@FIT "AMI diarization setup"
(Landini et al., 2022), in the copy maintained by pyannote. They are derived from
the AMI manual annotations v1.6.2 (word-level forced alignment; words only, no
vocal sounds), with adjacent words of the same speaker merged, and they come with
the official "Full-corpus-ASR" partition into train / dev / test meetings.

Everything here is text: no audio is needed to load the references.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import pandas as pd

SETUP_URL = "https://github.com/pyannote/AMI-diarization-setup"
SETUP_COMMIT = "67c2d539286e89f68952d5dcf83912bd9f01dfae"  # pinned: 24 Oct 2022
SPLITS = ("train", "dev", "test")
SITES = {"E": "Edinburgh", "I": "Idiap", "T": "TNO"}


def fetch_setup(dest: str | Path) -> Path:
    """Clone the reference files at the pinned commit (a few MB of text)."""
    dest = Path(dest)
    if not (dest / "only_words" / "rttms").exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--quiet", SETUP_URL, str(dest)], check=True)
    subprocess.run(["git", "-C", str(dest), "checkout", "--quiet", SETUP_COMMIT], check=True)
    return dest


def read_rttm(path: str | Path) -> pd.DataFrame:
    """One RTTM file -> rows (meeting, speaker, start, end), times in seconds."""
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            p = line.split()
            if len(p) < 8 or p[0] != "SPEAKER":
                continue
            start, dur = float(p[3]), float(p[4])
            rows.append((p[1], p[7], round(start, 3), round(start + dur, 3)))
    return pd.DataFrame(rows, columns=["meeting", "speaker", "start", "end"])


def load_references(setup_dir: str | Path, variant: str = "only_words") -> pd.DataFrame:
    """All reference speech segments, with the official split of each meeting."""
    frames = []
    for split in SPLITS:
        paths = sorted((Path(setup_dir) / variant / "rttms" / split).glob("*.rttm"))
        if not paths:
            raise FileNotFoundError(f"no RTTM files for split {split!r} under {setup_dir}")
        for path in paths:
            df = read_rttm(path)
            df["split"] = split
            frames.append(df)
    seg = pd.concat(frames, ignore_index=True)
    return seg.sort_values(["meeting", "start", "end", "speaker"]).reset_index(drop=True)


def load_durations(setup_dir: str | Path) -> dict[str, float]:
    """Recording length of each meeting in seconds, from the UEM files."""
    out = {}
    for path in sorted(Path(setup_dir).glob("uems/*/*.uem")):
        p = path.read_text(encoding="utf-8").split()
        out[p[0]] = float(p[3]) - float(p[2])
    return out


def speaker_disjoint_groups(seg: pd.DataFrame) -> dict[str, str]:
    """meeting -> group id, such that no speaker appears in two groups.

    Meetings that share a speaker are linked; groups are the connected components.
    AMI scenario meetings come in series of four (ES2002a-d) with the same four
    people, so a group is usually one series. Cross-validating over these groups
    means every model is tested on people it has never heard.
    """
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for speaker, g in seg.groupby("speaker"):
        meetings = sorted(g.meeting.unique())
        for m in meetings:
            find(m)
        for m in meetings[1:]:
            parent[find(m)] = find(meetings[0])
    roots: dict[str, list[str]] = {}
    for m in sorted(parent):
        roots.setdefault(find(m), []).append(m)
    # name each group after its first meeting, without the a/b/c/d suffix when it is a series
    names = {}
    for members in roots.values():
        first = members[0]
        name = first[:-1] if first[-1].isalpha() and first[-1].islower() else first
        for m in members:
            names[m] = name
    return names


def meeting_table(seg: pd.DataFrame, durations: dict[str, float]) -> pd.DataFrame:
    """One row per meeting: split, site, type, number of speakers, length, speaker-disjoint group."""
    groups = speaker_disjoint_groups(seg)
    rows = []
    for meeting, g in seg.groupby("meeting"):
        rows.append({
            "meeting": meeting,
            "split": g.split.iloc[0],
            "group": groups[meeting],
            "site": SITES.get(meeting[0], meeting[0]),
            "scenario": meeting[1] == "S",
            "n_speakers": g.speaker.nunique(),
            "duration_s": durations.get(meeting, float("nan")),
            "speech_s": float((g.end - g.start).sum()),
        })
    return pd.DataFrame(rows)
