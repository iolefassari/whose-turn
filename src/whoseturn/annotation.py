"""Measuring the pause detector against a human annotator.

The detector in ``pauses.py`` is a threshold on intensity. Before its pauses are used for task A it is scored
against manual annotation (PROTOCOL.md, section 3):

1. a sample of stretches in which the reference says that one person, and nobody else, is talking is exported
   as audio clips with empty Praat TextGrids (``solo_stretches``, ``sample_stretches``, ``write_textgrid``);
2. an annotator marks every pause in them without seeing the detector's output;
3. the two sets of pauses are compared (``score_clips``, ``summarise``):

- false pauses: reported by the detector, not in the annotation (precision);
- missed pauses: in the annotation, not found by the detector (recall);
- boundary error: how far the detector's start and end times are from the annotated ones, separately.

The matching rule (PROTOCOL.md, section 3): both sets are taken from ``min_pause_s`` (0.2 s) up; a pause on one
side is confirmed when at least half of it is covered by pauses on the other side, so a pause that the detector
splits in two (around a breath, say) is neither missed nor false; boundary errors come only from matched pairs,
one annotated and one detected pause that overlap each other and nothing else and are both confirmed. Splits,
merges and one-to-one overlaps that fail the rule are counted separately.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

TIER = "pause"
PAUSE_LABELS = {"p": "silent", "b": "breath", "o": "other sound"}
UNSURE = "x"
LENGTH_BINS = {"0.2-0.35 s": (0.2, 0.35), "0.35-0.7 s": (0.35, 0.7), "0.7 s or more": (0.7, np.inf)}
EPS = 1e-6


@dataclass(frozen=True)
class ValidationConfig:
    # the sample
    per_speaker: int = 4                # stretches drawn per speaker
    min_clip_s: float = 6.0             # shortest stretch drawn
    max_clip_s: float = 25.0            # longest stretch drawn
    # the comparison
    match_share: float = 0.5            # a pause is confirmed if this share of it is covered by the other side
    edge_s: float = 0.02                # pauses this close to a clip edge are cut by the clip: scored as edges
    # the criterion: requirements set for this project before the annotation
    min_precision: float = 0.85
    min_recall: float = 0.85
    min_recall_short: float = 0.75      # annotated pauses of 0.2-0.35 s
    max_start_error_s: float = 0.03     # median absolute error of the start of matched pauses
    max_end_error_s: float = 0.03       # median absolute error of the end of matched pauses


# --- the sample -------------------------------------------------------------------------------------------

def _union(intervals) -> list[tuple[float, float]]:
    out: list[list[float]] = []
    for a, b in sorted((float(a), float(b)) for a, b in intervals):
        if out and a <= out[-1][1] + EPS:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(a, b) for a, b in out]


def subtract(a: float, b: float, holes: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """[a, b] minus a sorted, non-overlapping list of intervals."""
    out, cur = [], a
    for h0, h1 in holes:
        if h1 <= cur:
            continue
        if h0 >= b:
            break
        if h0 > cur:
            out.append((cur, h0))
        cur = max(cur, h1)
        if cur >= b:
            break
    if cur < b:
        out.append((cur, b))
    return out


def solo_stretches(reference: pd.DataFrame, guard_s: float) -> pd.DataFrame:
    """Stretches in which the reference says that one speaker, and nobody else, is talking.

    ``reference``: inter-pausal units (meeting, speaker, start, end), as given to the pause detector. Other
    speakers' speech is widened by ``guard_s`` on each side, as in the detector, which analyses exactly these
    stretches. ``ref_start`` and ``ref_end`` are the edges of the unit the stretch lies in.
    """
    rows = []
    for meeting, g in reference.groupby("meeting", sort=True):
        for spk, own in g.groupby("speaker", sort=True):
            others = g[g.speaker != spk]
            holes = _union(zip(others.start - guard_s, others.end + guard_s))
            for r in own.itertuples():
                for s, e in subtract(float(r.start), float(r.end), holes):
                    rows.append((meeting, spk, round(s, 3), round(e, 3), float(r.start), float(r.end)))
    out = pd.DataFrame(rows, columns=["meeting", "speaker", "start", "end", "ref_start", "ref_end"])
    out["dur_s"] = (out.end - out.start).round(3)
    return out


def sample_stretches(stretches: pd.DataFrame, cfg: ValidationConfig = ValidationConfig(), seed: int = 0,
                     exclude: pd.DataFrame | None = None) -> pd.DataFrame:
    """``cfg.per_speaker`` stretches per speaker, ``min_clip_s`` to ``max_clip_s`` long, drawn with a fixed seed.

    ``exclude``: an earlier sample; stretches that overlap any of its clips are not drawn again.
    """
    s = stretches[(stretches.dur_s >= cfg.min_clip_s - EPS) & (stretches.dur_s <= cfg.max_clip_s + EPS)]
    if exclude is not None and len(exclude):
        used = [((exclude.meeting == r.meeting) & (exclude.start < r.end) & (exclude.end > r.start)).any()
                for r in s.itertuples()]
        s = s[~np.asarray(used, dtype=bool)]
    rng = np.random.default_rng(seed)
    picks = [g.iloc[np.sort(rng.choice(len(g), size=min(cfg.per_speaker, len(g)), replace=False))]
             for _, g in s.groupby("speaker", sort=True)]
    if not picks:
        return pd.DataFrame(columns=["clip_id", *stretches.columns])
    out = pd.concat(picks).sort_values(["meeting", "start"]).reset_index(drop=True)
    out.insert(0, "clip_id", [f"clip{i + 1:02d}" for i in range(len(out))])
    return out


# --- Praat TextGrids --------------------------------------------------------------------------------------

def _num(x: float) -> str:
    return f"{float(x):.6f}".rstrip("0").rstrip(".") or "0"


def write_textgrid(path: str | Path, xmax: float, tiers: dict[str, list[tuple[float, float, str]]],
                   xmin: float = 0.0) -> None:
    """A TextGrid in Praat's long text format, with interval tiers; gaps are filled with empty intervals."""
    def q(s: str) -> str:
        return '"' + str(s).replace('"', '""') + '"'

    lines = ['File type = "ooTextFile"', 'Object class = "TextGrid"', "", f"xmin = {_num(xmin)}",
             f"xmax = {_num(xmax)}", "tiers? <exists>", f"size = {len(tiers)}", "item []:"]
    for k, (name, intervals) in enumerate(tiers.items(), 1):
        filled, cur = [], xmin
        for a, b, label in sorted(intervals):
            if a > cur + EPS:
                filled.append((cur, a, ""))
            filled.append((a, b, label))
            cur = b
        if cur < xmax - EPS or not filled:
            filled.append((cur, xmax, ""))
        lines += [f"    item [{k}]:", '        class = "IntervalTier"', f"        name = {q(name)}",
                  f"        xmin = {_num(xmin)}", f"        xmax = {_num(xmax)}", f"        intervals: size = {len(filled)}"]
        for j, (a, b, label) in enumerate(filled, 1):
            lines += [f"        intervals [{j}]:", f"            xmin = {_num(a)}", f"            xmax = {_num(b)}",
                      f"            text = {q(label)}"]
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


_TOKEN = re.compile(r'"((?:[^"]|"")*)"|(-?\d+(?:\.\d*)?(?:[eE][-+]?\d+)?)')


def read_textgrid(path: str | Path) -> dict[str, list[tuple[float, float, str]]]:
    """Interval tiers of a TextGrid saved by Praat (long or short text format, UTF-8 or UTF-16).

    Returns {tier name: [(start, end, label), ...]}, without the empty intervals.
    """
    raw = Path(path).read_bytes()
    text = raw.decode("utf-16") if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else raw.decode("utf-8-sig")
    text = re.sub(r"\[\s*\d*\s*\]", "", text)          # 'item [1]:', 'intervals [3]:' carry no data
    tokens = [m.group(1).replace('""', '"') if m.group(1) is not None else float(m.group(2))
              for m in _TOKEN.finditer(text)]
    if tokens[:2] != ["ooTextFile", "TextGrid"]:
        raise ValueError(f"{path} is not a TextGrid in text format")
    pos = 4                                              # file type, object class, xmin, xmax
    n_tiers = int(tokens[pos])
    pos += 1
    tiers: dict[str, list[tuple[float, float, str]]] = {}
    for _ in range(n_tiers):
        kind, name, n = tokens[pos], tokens[pos + 1], int(tokens[pos + 4])
        pos += 5
        if kind == "IntervalTier":
            items = [tokens[pos + 3 * i: pos + 3 * i + 3] for i in range(n)]
            tiers[name] = [(float(a), float(b), str(lab).strip()) for a, b, lab in items if str(lab).strip()]
            pos += 3 * n
        else:                                            # a point tier: (time, mark) pairs
            pos += 2 * n
    return tiers


def read_annotations(manifest: pd.DataFrame, folder: str | Path) -> tuple[pd.DataFrame, list[str]]:
    """The intervals marked in each clip's TextGrid, in meeting time, and the clips that have no TextGrid.

    Raises ValueError on labels other than p, b, o and x, naming the clip, so that typos are fixed, not scored.
    """
    rows, missing, bad = [], [], []
    for c in manifest.itertuples():
        path = Path(folder) / f"{c.clip_id}.TextGrid"
        if not path.exists():
            missing.append(c.clip_id)
            continue
        tiers = read_textgrid(path)
        tier = tiers.get(TIER, next(iter(tiers.values())) if len(tiers) == 1 else [])
        for a, b, label in tier:
            label = label.lower()
            if label not in PAUSE_LABELS and label != UNSURE:
                bad.append(f"{c.clip_id} at {a:.2f} s: {label!r}")
            rows.append((c.clip_id, round(c.start + a, 3), round(c.start + b, 3), label))
    if bad:
        raise ValueError("labels other than p, b, o, x: " + "; ".join(bad))
    return pd.DataFrame(rows, columns=["clip_id", "start", "end", "label"]), missing


# --- the comparison ---------------------------------------------------------------------------------------

def _covered(a: float, b: float, others: list[tuple[float, float]]) -> float:
    return sum(max(0.0, min(b, y) - max(a, x)) for x, y in others)


def _length_bin(d: float) -> str:
    for name, (lo, hi) in LENGTH_BINS.items():
        if lo - EPS <= d < hi - EPS:
            return name
    return "under 0.2 s"


def score_clips(manifest: pd.DataFrame, annotated: pd.DataFrame, detected: pd.DataFrame,
                cfg: ValidationConfig = ValidationConfig(), min_pause_s: float = 0.2) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare the detector's pauses with the annotated ones, clip by clip.

    ``annotated``: from ``read_annotations``. ``detected``: the detector's ``pauses.csv`` (meeting, speaker,
    start, end, kind). Returns (one row per scored pause, from either side; one row per clip edge that is also
    the edge of a reference unit, with the speech onset or offset found by each side).

    Pauses closer than ``edge_s`` to a clip edge, or overlapping an interval marked x, are not scored.
    """
    rows, edges = [], []
    for c in manifest.itertuples():
        a = annotated[annotated.clip_id == c.clip_id]
        unsure = list(zip(a[a.label == UNSURE].start, a[a.label == UNSURE].end))
        marked = a[a.label.isin(PAUSE_LABELS)]
        d = detected[(detected.meeting == c.meeting) & (detected.speaker == c.speaker)
                     & (detected.start < c.end) & (detected.end > c.start)]

        def scored(x0: float, x1: float) -> bool:
            if x1 - x0 < min_pause_s - EPS or x0 < c.start + cfg.edge_s or x1 > c.end - cfg.edge_s:
                return False
            return not any(u0 < x1 and u1 > x0 for u0, u1 in unsure)

        ann = [(r.start, r.end, r.label) for r in marked.itertuples() if scored(r.start, r.end)]
        det = [(r.start, r.end) for r in d[d.kind == "internal"].itertuples() if scored(r.start, r.end)]
        ann_iv = [(x, y) for x, y, _ in ann]
        ann_partners = [[j for j, (p, q) in enumerate(det) if p < y and q > x] for x, y in ann_iv]
        det_partners = [[i for i, (p, q) in enumerate(ann_iv) if p < y and q > x] for x, y in det]
        ann_ok = [_covered(x, y, det) >= cfg.match_share * (y - x) - EPS for x, y in ann_iv]
        det_ok = [_covered(x, y, ann_iv) >= cfg.match_share * (y - x) - EPS for x, y in det]
        for i, (x, y, label) in enumerate(ann):
            row = {"clip_id": c.clip_id, "side": "annotation", "label": label, "start": x, "end": y,
                   "dur_s": round(y - x, 3), "length": _length_bin(y - x), "partners": len(ann_partners[i]),
                   "confirmed": ann_ok[i], "pair": "", "start_error_s": np.nan, "end_error_s": np.nan}
            if len(ann_partners[i]) == 1 and len(det_partners[ann_partners[i][0]]) == 1:     # one to one
                j = ann_partners[i][0]
                if ann_ok[i] and det_ok[j]:
                    row["pair"] = "matched"
                    row["start_error_s"] = round(det[j][0] - x, 3)                     # detector minus annotation
                    row["end_error_s"] = round(det[j][1] - y, 3)
                else:
                    row["pair"] = "one to one, not matched"
            rows.append(row)
        for j, (x, y) in enumerate(det):
            rows.append({"clip_id": c.clip_id, "side": "detector", "label": "", "start": x, "end": y,
                         "dur_s": round(y - x, 3), "length": _length_bin(y - x), "partners": len(det_partners[j]),
                         "confirmed": det_ok[j], "pair": "", "start_error_s": np.nan, "end_error_s": np.nan})

        # speech onset and offset where the clip edge is also the edge of a reference unit
        for side, edge, ref in (("onset", c.start, c.ref_start), ("offset", c.end, c.ref_end)):
            if abs(edge - ref) > 1e-3 or any(abs(u0 - edge) <= cfg.edge_s or abs(u1 - edge) <= cfg.edge_s
                                             for u0, u1 in unsure):
                continue
            if side == "onset":
                at = marked[(marked.start <= edge + cfg.edge_s)]
                ann_t = float(at.end.max()) if len(at) else edge
                lead = d[(d.kind == "lead") & ((d.start - ref).abs() <= 1e-3)]
                det_t = float(lead.end.max()) if len(lead) else ref
            else:
                at = marked[(marked.end >= edge - cfg.edge_s)]
                ann_t = float(at.start.min()) if len(at) else edge
                trail = d[(d.kind == "trail") & ((d.end - ref).abs() <= 1e-3)]
                det_t = float(trail.start.min()) if len(trail) else ref
            edges.append({"clip_id": c.clip_id, "edge": side, "annotation_s": round(ann_t, 3),
                          "detector_s": round(det_t, 3), "error_s": round(det_t - ann_t, 3)})
    cols = ["clip_id", "side", "label", "start", "end", "dur_s", "length", "partners", "confirmed", "pair",
            "start_error_s", "end_error_s"]
    return pd.DataFrame(rows, columns=cols), pd.DataFrame(edges, columns=["clip_id", "edge", "annotation_s",
                                                                          "detector_s", "error_s"])


def _per_clip(pauses: pd.DataFrame, clip_ids) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Per clip: (confirmed, total) for detected pauses, annotated pauses and short annotated pauses."""
    ann, det = pauses[pauses.side == "annotation"], pauses[pauses.side == "detector"]
    out = {}
    for key, g in (("precision", det), ("recall", ann), ("recall_short", ann[ann.length == "0.2-0.35 s"])):
        grouped = g.groupby("clip_id").confirmed
        out[key] = (grouped.sum().reindex(clip_ids, fill_value=0).to_numpy(float),
                    grouped.size().reindex(clip_ids, fill_value=0).to_numpy(float))
    return out


def summarise(pauses: pd.DataFrame, edges: pd.DataFrame, cfg: ValidationConfig = ValidationConfig(),
              clip_ids=None, n_boot: int = 2000, seed: int = 0) -> pd.DataFrame:
    """One row per quantity: value, 95% interval from resampling clips, the counts behind it, and the criterion
    where there is one.

    ``clip_ids``: every clip that was annotated, including clips in which nobody paused (they count when clips
    are resampled). Defaults to the clips that appear in ``pauses``.
    """
    ann, det = pauses[pauses.side == "annotation"], pauses[pauses.side == "detector"]
    matched = ann[ann.pair == "matched"]
    clip_ids = list(pauses.clip_id.unique()) if clip_ids is None else list(clip_ids)
    counts = _per_clip(pauses, clip_ids)
    point = {k: (hit.sum() / tot.sum() if tot.sum() else np.nan) for k, (hit, tot) in counts.items()}
    errors = {side: matched[f"{side}_error_s"].abs().to_numpy() for side in ("start", "end")}

    def quantiles(values: np.ndarray) -> tuple[float, float]:
        return (float(np.median(values)), float(np.percentile(values, 90))) if len(values) else (np.nan, np.nan)

    point_err = {side: quantiles(v) for side, v in errors.items()}
    intervals: dict[str, tuple[float, float]] = {}
    if len(clip_ids) > 1 and n_boot:
        idx = np.random.default_rng(seed).integers(0, len(clip_ids), size=(n_boot, len(clip_ids)))
        for k, (hit, tot) in counts.items():
            num, den = hit[idx].sum(axis=1), tot[idx].sum(axis=1)
            ratio = np.divide(num, den, out=np.full(n_boot, np.nan), where=den > 0)
            if np.isfinite(ratio).any():
                intervals[k] = tuple(np.nanpercentile(ratio, [2.5, 97.5]))
        for side in ("start", "end"):
            by_clip = {c: g[f"{side}_error_s"].abs().to_numpy() for c, g in matched.groupby("clip_id")}
            per = [by_clip.get(c, np.empty(0)) for c in clip_ids]
            boots = np.array([quantiles(np.concatenate([per[k] for k in row])) for row in idx])
            for q, name in enumerate(("median", "p90")):
                b = boots[:, q]
                if np.isfinite(b).any():
                    intervals[f"{side}_{name}"] = tuple(np.nanpercentile(b, [2.5, 97.5]))

    rows = []

    def add(quantity, value, n, hits=np.nan, criterion=None, passed=None, key=None):
        lo, hi = intervals.get(key, (np.nan, np.nan))
        rows.append({"quantity": quantity, "value": value, "low": lo, "high": hi, "hits": hits, "n": n,
                     "criterion": criterion, "passed": passed})

    def rate(g: pd.DataFrame) -> tuple[float, int, int]:
        return (g.confirmed.mean() if len(g) else np.nan), int(g.confirmed.sum()), len(g)

    short = ann[ann.length == "0.2-0.35 s"]
    add("precision: detected pauses that are real", point["precision"], len(det), int(det.confirmed.sum()),
        f">= {cfg.min_precision}", bool(point["precision"] >= cfg.min_precision), "precision")
    add("recall: annotated pauses found", point["recall"], len(ann), int(ann.confirmed.sum()),
        f">= {cfg.min_recall}", bool(point["recall"] >= cfg.min_recall), "recall")
    add("recall, pauses of 0.2-0.35 s", point["recall_short"], len(short), int(short.confirmed.sum()),
        f">= {cfg.min_recall_short}", bool(point["recall_short"] >= cfg.min_recall_short), "recall_short")
    for side, limit in (("start", cfg.max_start_error_s), ("end", cfg.max_end_error_s)):
        med = point_err[side][0]
        add(f"{side} error, median absolute (s)", med, len(errors[side]), criterion=f"<= {limit}",
            passed=bool(med <= limit), key=f"{side}_median")
    for side in ("start", "end"):
        add(f"{side} error, 90th percentile absolute (s)", point_err[side][1], len(errors[side]), key=f"{side}_p90")
    for side in ("start", "end"):
        signed = matched[f"{side}_error_s"]
        add(f"{side} error, median signed (s), detector minus annotation", signed.median() if len(signed) else np.nan,
            len(signed))
    for name in LENGTH_BINS:
        if name != "0.2-0.35 s":                                      # that one is a criterion, above
            value, hits, n = rate(ann[ann.length == name])
            add(f"recall, pauses of {name}", value, n, hits)
    for name in LENGTH_BINS:
        value, hits, n = rate(det[det.length == name])
        add(f"precision, detected pauses of {name}", value, n, hits)
    for label, meaning in PAUSE_LABELS.items():
        value, hits, n = rate(ann[ann.label == label])
        add(f"recall, pauses marked {label} ({meaning})", value, n, hits)
    add("annotated pauses split by the detector", int((ann.partners > 1).sum()), len(ann))
    add("detected pauses that merge annotated ones", int((det.partners > 1).sum()), len(det))
    add("one-to-one overlaps that fail the matching rule", int((ann.pair == "one to one, not matched").sum()),
        len(ann))
    for side in ("onset", "offset"):
        e = edges[edges.edge == side].error_s.abs().to_numpy() if len(edges) else np.empty(0)
        med, p90 = quantiles(e)
        add(f"speech {side} at unit edges, median absolute error (s)", med, len(e))
        add(f"speech {side} at unit edges, 90th percentile absolute error (s)", p90, len(e))
    out = pd.DataFrame(rows)
    out[["value", "low", "high"]] = out[["value", "low", "high"]].astype(float).round(3)
    return out


def criterion_met(summary: pd.DataFrame) -> bool:
    """True when every quantity that has a criterion meets it."""
    checked = summary[summary.criterion.notna()]
    return bool(len(checked)) and bool(checked.passed.astype(bool).all())


ANNOTATION_RULES = """\
Manual pause annotation: rules (PROTOCOL.md, section 3)

Each clip is a stretch in which, according to the reference, one person and nobody else is talking.
The output of the pause detector is deliberately not included: annotate without looking at it.

In Praat: Open > Read from file... the WAV and the TextGrid with the same name; select both; View & Edit.
Or let annotate.praat open the clips one after the other: Praat > Open Praat script... > annotate.praat >
Run; it saves each TextGrid when you click, and can start again from any clip.

Go through the whole clip. In the tier "pause", mark every interval of about 100 ms or more in which that
person produces no speech sound, wherever it is, with one of these labels:

  p   silent pause
  b   pause with an audible breath
  o   pause in which someone else makes a sound (laughter, a cough, a backchannel such as "mm")
      or there is noise
  x   cannot tell whether the person is speaking: this stretch is left out of the scores

Filled pauses (uh, um, mm), lengthened sounds and very quiet speech are speech, not pauses. An "mm" by the
person ends the pause; the same sound from someone else, while the person is silent, does not: that pause is
labelled o. Put each boundary where the speech sound stops or starts again, using waveform and spectrogram.
Mark silences at the very start or end of a clip too. Leave everything else empty.

Save with File > Save TextGrid as text file..., keeping the file name (clip01.TextGrid, ...).
"""

ANNOTATION_PRAAT_SCRIPT = """\
# Opens the clips of this folder one after the other in Praat's TextGrid editor and saves each TextGrid
# when you click. Run it from this folder: Praat > Open Praat script... > annotate.praat > Run.
form Annotate the pause clips
    natural First_clip 1
endform
list = Create Strings as file list: "clips", "clip*.TextGrid"
Sort
n = Get number of strings
i = first_clip
stop = 0
while i <= n and stop = 0
    selectObject: list
    file$ = Get string: i
    name$ = file$ - ".TextGrid"
    sound = Read from file: name$ + ".wav"
    grid = Read from file: name$ + ".TextGrid"
    selectObject: sound, grid
    View & Edit
    beginPause: "Clip " + string$ (i) + " of " + string$ (n) + ": " + name$
        comment: "Mark the pauses in the tier ""pause"" (p, b, o, x), then click below."
    clicked = endPause: "Save, next clip", "Save and stop", 1
    selectObject: grid
    Save as text file: name$ + ".TextGrid"
    removeObject: sound, grid
    if clicked = 2
        stop = 1
    endif
    i = i + 1
endwhile
removeObject: list
if stop = 1
    writeInfoLine: "Saved up to clip ", i - 1, ". Next time, start from clip ", i, "."
else
    writeInfoLine: "All ", n, " clips saved."
endif
"""
