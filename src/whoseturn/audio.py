"""Getting and reading AMI audio (the headset mix: one 16 kHz mono file per meeting).

Two sources hold the same files: the corpus mirror at the University of Edinburgh, and a copy on Hugging Face
prepared by the diarizers project (``diarizers-community/ami``, configuration ``ihm``), stored in blocks of several
meetings without their names. ``fetch_from_hf`` identifies each meeting of that copy against the reference timing
before writing it out.
"""
from __future__ import annotations

import http.client
import io
import re
import shutil
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

MIRRORS = (
    "https://groups.inf.ed.ac.uk/ami/AMICorpusMirror/amicorpus/{m}/audio/{m}.Mix-Headset.wav",
    "http://groups.inf.ed.ac.uk/ami/AMICorpusMirror/amicorpus/{m}/audio/{m}.Mix-Headset.wav",
)
# one short meeting per recording site, plus one non-scenario meeting; all from the official dev set
PILOT = ("ES2011a", "IS1008a", "TS3004a", "IB4001")

HF_REPO = "diarizers-community/ami"
HF_CONFIG = "ihm"                                     # the headset mix
HF_SPLITS = {"train": "train", "dev": "validation", "test": "test"}
_MEETING_ID = re.compile(r"(?<![A-Za-z0-9])([A-Z]{2}\d{4}[a-d]?)(?![A-Za-z0-9])")


def audio_path(audio_dir: str | Path, meeting: str) -> Path:
    return Path(audio_dir) / f"{meeting}.Mix-Headset.wav"


def download(meeting: str, audio_dir: str | Path, urls: tuple[str, ...] = MIRRORS, retries: int = 3,
             chunk: int = 1 << 20) -> Path:
    """Download one meeting's headset mix; a finished file is never downloaded twice.

    The data are written to ``<name>.part`` and renamed only when the size announced by
    the server has arrived, and an interrupted download is resumed where it stopped.
    """
    dest = audio_path(audio_dir, meeting)
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    last_error: Exception | None = None
    for attempt in range(retries):
        for template in urls:
            url = template.format(m=meeting)
            done = part.stat().st_size if part.exists() else 0
            request = urllib.request.Request(url, headers={"Range": f"bytes={done}-"} if done else {})
            try:
                with urllib.request.urlopen(request, timeout=60) as response:
                    if done and response.status != 206:      # the server ignored the range: start again
                        done = 0
                    length = response.headers.get("Content-Length")
                    total = done + int(length) if length is not None else None
                    with open(part, "ab" if done else "wb") as f:
                        while True:
                            block = response.read(chunk)
                            if not block:
                                break
                            f.write(block)
                if total is not None and part.stat().st_size != total:
                    raise ConnectionError(f"got {part.stat().st_size} of {total} bytes")
                part.rename(dest)
                return dest
            except urllib.error.HTTPError as e:
                if e.code == 416 and done:                    # nothing left to fetch: the part file is complete
                    part.rename(dest)
                    return dest
                last_error = e
            except (urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError) as e:
                last_error = e
        time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"could not download {meeting}: {last_error}")


def read_wav(path: str | Path, expected_sr: int = 16_000) -> tuple[np.ndarray, int]:
    """Mono float32 samples and the sampling rate; refuses anything that is not what we expect."""
    import soundfile as sf

    wav, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != expected_sr:
        raise ValueError(f"{path}: sampling rate {sr} Hz, expected {expected_sr} Hz")
    return wav, sr


# --- the copy on Hugging Face ----------------------------------------------------------------------------

def match_score(starts, reference_starts, tol: float = 0.05) -> float:
    """Share of the reference segment starts that ``starts`` reproduces within ``tol`` seconds."""
    s = np.sort(np.asarray(starts, dtype=float))
    r = np.asarray(reference_starts, dtype=float)
    if len(s) == 0 or len(r) == 0:
        return 0.0
    i = np.searchsorted(s, r)
    left, right = s[np.clip(i - 1, 0, len(s) - 1)], s[np.clip(i, 0, len(s) - 1)]
    return float((np.minimum(np.abs(r - left), np.abs(r - right)) <= tol).mean())


def identify(starts, duration_s: float, candidates: dict[str, tuple[np.ndarray, float]], path: str | None = None,
             min_score: float = 0.5, margin: float = 0.2) -> tuple[str | None, str]:
    """Which meeting a row of the Hugging Face copy holds.

    ``candidates``: every meeting of the split, with its reference segment starts and its length in seconds. A
    meeting name in the file name settles it. Otherwise the row's own segment starts must reproduce one meeting's
    clearly better than any other's (score at least ``min_score``, ahead by ``margin``) and the audio must not be
    shorter than that meeting; failing that, a length that matches one meeting only. Returns (meeting or None, how).
    """
    named = _MEETING_ID.search(path or "")
    if named and named.group(1) in candidates:
        return named.group(1), "file name"
    scores = sorted(((match_score(starts, ref), m) for m, (ref, _) in candidates.items()), reverse=True)
    if scores:
        best_score, best = scores[0]
        second = scores[1][0] if len(scores) > 1 else 0.0
        if best_score >= min_score and best_score - second >= margin and duration_s >= candidates[best][1] - 2.0:
            return best, f"segment starts ({best_score:.2f})"
    close = [m for m, (_, length) in candidates.items() if abs(length - duration_s) <= 1.0]
    if len(close) == 1:
        return close[0], "length"
    if scores:
        return None, f"unidentified (closest {scores[0][1]}, {scores[0][0]:.2f})"
    return None, "unidentified"


def fetch_from_hf(meetings: dict[str, str], audio_dir: str | Path, reference: pd.DataFrame,
                  lengths: dict[str, float], repo: str = HF_REPO, config: str = HF_CONFIG,
                  work_dir: str | Path | None = None, log=print) -> dict[str, str]:
    """Write the headset mix of ``meetings`` ({meeting: split in our partition}) from the Hugging Face copy.

    ``reference``: the reference segments (meeting, start, split), used to identify the rows; ``lengths``: the
    reference length of each meeting. Blocks are downloaded one at a time and deleted once read, and the search
    stops when every meeting has been found. Samples are copied unchanged (16-bit PCM). Returns
    {meeting: how it was identified}; meetings not found are simply missing from it.
    """
    import pyarrow.parquet as pq
    import soundfile as sf
    from huggingface_hub import hf_hub_download, list_repo_files

    audio_dir = Path(audio_dir)
    audio_dir.mkdir(parents=True, exist_ok=True)
    work = Path(work_dir) if work_dir is not None else audio_dir / ".hf_download"
    files = list_repo_files(repo, repo_type="dataset")
    found: dict[str, str] = {}
    try:
        for split in sorted(set(meetings.values())):
            wanted = {m for m, sp in meetings.items() if sp == split}
            in_split = reference[reference.split == split]
            candidates = {m: (np.sort(g.start.to_numpy(dtype=float)), float(lengths[m]))
                          for m, g in in_split.groupby("meeting") if m in lengths}
            prefix = f"{config}/{HF_SPLITS[split]}-"
            for shard in sorted(f for f in files if f.startswith(prefix) and f.endswith(".parquet")):
                if not wanted:
                    break
                local = Path(hf_hub_download(repo, shard, repo_type="dataset", local_dir=str(work)))
                try:
                    table = pq.ParquetFile(str(local))
                    for k, batch in enumerate(table.iter_batches(batch_size=1, columns=["audio", "timestamps_start"])):
                        row = batch.to_pylist()[0]
                        audio = row.get("audio") or {}
                        data = audio.get("bytes")
                        if data is None:
                            raise RuntimeError(f"{shard}: a row carries no audio")
                        info = sf.info(io.BytesIO(data))
                        meeting, how = identify(row.get("timestamps_start") or [], info.frames / info.samplerate,
                                                candidates, audio.get("path"))
                        if meeting not in wanted:
                            log(f"  {shard}, row {k + 1}: {info.frames / info.samplerate / 60:.1f} min, "
                                f"{meeting or 'not a meeting of ours'} by {how}, not needed")
                            continue
                        wav, sr = sf.read(io.BytesIO(data), dtype="int16", always_2d=False)
                        dest = audio_path(audio_dir, meeting)
                        part = dest.with_name(dest.name + ".part")
                        sf.write(str(part), wav, sr, subtype="PCM_16", format="WAV")
                        part.replace(dest)
                        wanted.discard(meeting)
                        found[meeting] = how
                        log(f"{meeting}: from {repo} ({shard}), identified by {how}")
                finally:
                    local.unlink(missing_ok=True)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return found

