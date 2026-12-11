"""Getting and reading AMI audio (the headset mix: one 16 kHz mono file per meeting)."""
from __future__ import annotations

import http.client
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

MIRRORS = (
    "https://groups.inf.ed.ac.uk/ami/AMICorpusMirror/amicorpus/{m}/audio/{m}.Mix-Headset.wav",
    "http://groups.inf.ed.ac.uk/ami/AMICorpusMirror/amicorpus/{m}/audio/{m}.Mix-Headset.wav",
)
# one short meeting per recording site, plus one non-scenario meeting; all from the official dev set
PILOT = ("ES2011a", "IS1008a", "TS3004a", "IB4001")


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
