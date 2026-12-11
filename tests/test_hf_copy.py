"""The copy of AMI on Hugging Face: meetings without names, identified against the reference timing (offline)."""
import io
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import soundfile as sf

import huggingface_hub
from whoseturn.audio import audio_path, fetch_from_hf, identify, match_score

SR = 16_000
SCHEMA = pa.schema([("audio", pa.struct([("bytes", pa.binary()), ("path", pa.string())])),
                    ("timestamps_start", pa.list_(pa.float64())), ("timestamps_end", pa.list_(pa.float64())),
                    ("speakers", pa.list_(pa.string()))])


def wav_bytes(samples: np.ndarray) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, samples, SR, subtype="PCM_16", format="WAV")
    return buf.getvalue()


def row(samples: np.ndarray, starts, path=None) -> dict:
    return {"audio": {"bytes": wav_bytes(samples), "path": path}, "timestamps_start": list(starts),
            "timestamps_end": [s + 0.5 for s in starts], "speakers": ["A"] * len(starts)}


class FakeHub:
    """Serves parquet files from a local folder in place of the Hub, and records what was downloaded."""

    def __init__(self, folder: Path, files: dict[str, list[dict]]):
        self.folder, self.downloads = folder, []
        for name, rows in files.items():
            (folder / name).parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(pa.Table.from_pylist(rows, schema=SCHEMA), folder / name, row_group_size=1)
        self.names = ["README.md", *files]

    def list_repo_files(self, repo, repo_type=None):
        return list(self.names)

    def hf_hub_download(self, repo, filename, repo_type=None, local_dir=None):
        self.downloads.append(filename)
        dest = Path(local_dir) / filename
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(self.folder / filename, dest)
        return str(dest)


@pytest.fixture
def hub(monkeypatch, tmp_path):
    def install(files):
        fake = FakeHub(tmp_path / "hub", files)
        monkeypatch.setattr(huggingface_hub, "list_repo_files", fake.list_repo_files)
        monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake.hf_hub_download)
        return fake
    return install


def test_match_score():
    assert match_score([1.0, 5.02, 9.0], [1.0, 5.0, 9.0, 13.0]) == 0.75
    assert match_score([], [1.0]) == 0.0
    assert match_score([3.0], [1.0, 3.04]) == 0.5


def test_identify_by_segment_starts_length_or_name():
    starts = {"ES2011a": np.arange(1.0, 90, 7.3), "ES2011b": np.arange(2.0, 90, 7.3), "IS1008a": np.arange(5.0, 280, 11.0)}
    cands = {"ES2011a": (starts["ES2011a"], 100.0), "ES2011b": (starts["ES2011b"], 100.4),
             "IS1008a": (starts["IS1008a"], 300.0)}
    noisy = starts["ES2011a"] + np.random.default_rng(0).uniform(-0.01, 0.01, len(starts["ES2011a"]))
    assert identify(noisy, 100.0, cands) == ("ES2011a", "segment starts (1.00)")
    assert identify([], 300.2, cands) == ("IS1008a", "length")
    assert identify([], 100.2, cands)[0] is None                          # two meetings are that long
    assert identify([], 0.0, cands, path="amicorpus/ES2011b/audio/ES2011b.Mix-Headset.wav") == ("ES2011b", "file name")
    assert identify(starts["ES2011a"], 50.0, cands)[0] is None              # right starts, but audio far too short


def meetings_and_hub(hub):
    rng = np.random.default_rng(1)
    audio = {m: (rng.normal(0, 3000, int(sec * SR))).astype(np.int16)
             for m, sec in [("ES2011a", 3.0), ("ES2011b", 3.0), ("IS1008a", 2.0), ("TS3005a", 4.0)]}
    starts = {"ES2011a": [0.1, 0.9, 1.7, 2.4], "ES2011b": [0.3, 1.2, 2.0, 2.6], "IS1008a": [0.2, 1.1],
              "TS3005a": [0.5, 1.5, 2.5, 3.5]}
    split = {"ES2011a": "dev", "ES2011b": "dev", "IS1008a": "dev", "TS3005a": "train"}
    reference = pd.DataFrame([(m, "A", s, s + 0.5, split[m]) for m in starts for s in starts[m]],
                             columns=["meeting", "speaker", "start", "end", "split"])
    lengths = {m: len(a) / SR for m, a in audio.items()}
    fake = hub({"ihm/validation-00000-of-00002.parquet": [row(audio["ES2011b"], starts["ES2011b"]),
                                                           row(audio["ES2011a"], starts["ES2011a"])],
                "ihm/validation-00001-of-00002.parquet": [row(audio["IS1008a"], starts["IS1008a"])],
                "ihm/train-00000-of-00001.parquet": [row(audio["TS3005a"], starts["TS3005a"])]})
    return audio, reference, lengths, fake


def test_fetch_writes_the_right_meetings_unchanged(hub, tmp_path):
    audio, reference, lengths, fake = meetings_and_hub(hub)
    out, work, said = tmp_path / "audio", tmp_path / "work", []
    found = fetch_from_hf({"ES2011a": "dev", "IS1008a": "dev"}, out, reference, lengths, work_dir=work, log=said.append)
    assert set(found) == {"ES2011a", "IS1008a"} and all(h.startswith("segment starts") for h in found.values())
    for m in found:
        wav, sr = sf.read(str(audio_path(out, m)), dtype="int16")
        assert sr == SR and np.array_equal(wav, audio[m])                   # same samples, not just same length
    assert not audio_path(out, "ES2011b").exists()                         # same length as ES2011a: told apart
    assert fake.downloads == ["ihm/validation-00000-of-00002.parquet", "ihm/validation-00001-of-00002.parquet"]
    assert not work.exists()                                               # downloaded blocks are deleted
    assert sum("identified by" in line for line in said) == 2
    assert any("ES2011b by segment starts" in line and "not needed" in line for line in said)


def test_fetch_stops_when_everything_is_found(hub, tmp_path):
    _, reference, lengths, fake = meetings_and_hub(hub)
    found = fetch_from_hf({"ES2011a": "dev"}, tmp_path / "audio", reference, lengths, work_dir=tmp_path / "w",
                          log=lambda *_: None)
    assert list(found) == ["ES2011a"]
    assert fake.downloads == ["ihm/validation-00000-of-00002.parquet"]
