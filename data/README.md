# Data

Apart from the manual pause annotations to come (last section), nothing in this folder is data: the corpus is
downloaded by the scripts and never committed.

## Sources

| what | from | licence | fetched by |
|---|---|---|---|
| Reference timing (who spoke when), official partition, meeting lengths | [`pyannote/AMI-diarization-setup`](https://github.com/pyannote/AMI-diarization-setup), a copy of the BUT Speech@FIT setup (Landini et al. 2022), pinned at commit `67c2d539` | repository: Apache 2.0; content derived from AMI (CC BY 4.0) | `scripts/01_get_references.py` → `data/ami_setup/` |
| Audio: headset mix, one 16 kHz mono file per meeting, about 2 MB per minute | the copy on Hugging Face prepared by the diarizers project ([`diarizers-community/ami`](https://huggingface.co/datasets/diarizers-community/ami), configuration `ihm`); the [AMI corpus mirror](https://groups.inf.ed.ac.uk/ami/download/) of the University of Edinburgh as fallback | CC BY 4.0 | `scripts/04_download_audio.py` → `audio/` |
| Transcripts and dialogue acts (planned: words system, addressee analysis) | AMI manual annotations v1.6.2, University of Edinburgh | CC BY 4.0 | a later script |

The copy on Hugging Face stores meetings in blocks, without their names. `scripts/04_download_audio.py`
identifies each one by checking which meeting's reference segment starts it reproduces (and that it is not
shorter than that meeting), prints how each was identified, and checks every file's length against the reference.
It became the default source on 11 December 2026, when the Edinburgh server answered with errors (HTTP 503).

The AMI Meeting Corpus was created by the AMI Consortium and is distributed by the University of Edinburgh under
the Creative Commons Attribution 4.0 licence. Cite: Carletta et al. (2006), *The AMI meeting corpus: a
pre-announcement*, MLMI 2005, Springer.

## What the reference timing is

RTTM files with one line per stretch of speech: meeting, speaker, start, duration. They were derived from the manual
annotations v1.6.2: every transcribed word counts as speech (vocal sounds such as laughter do not), and adjacent
words of the same speaker are merged. Most times are on a 10 ms grid. Speaker names are global (`FEE005`), so the same
person can be followed across meetings.

| | meetings | groups of speakers | hours | speakers |
|---|---|---|---|---|
| train | 136 | 28 | 80.7 | 152 |
| dev | 18 | 3 | 9.7 | 21 |
| test | 16 | 4 | 9.1 | 16 |

No speaker appears in two splits (`results/v0/partition.csv`). Inside a split, meetings that share a speaker form
a group; the scenario meetings come in series of four with the same four people, and the Idiap meetings share
speakers across series (one group of 36 meetings in train, one of 10 in dev).

## What it does not contain

**Short pauses.** Word times come from forced alignment inside manually cut segments, where words abut. Of the
silences between one speaker's consecutive segments, 0.1% are shorter than 0.2 s, 0.7% shorter than 0.5 s and 3.6%
shorter than 1 s (`results/v0/same_speaker_pauses.csv`, development meetings). A stretch of "speech" in the
reference can therefore contain pauses of several hundred milliseconds. `src/whoseturn/pauses.py` recovers them
from the audio; `PROTOCOL.md` section 3 gives the method and its parameters.

**Vocal sounds.** Laughter, coughs and breaths are not in the words-only references. A laugh by a listener during
someone's pause can mask that pause in the headset mix; this makes the pause detector conservative.

## What is redistributed here

Only derived summary tables and figures in `results/` (CC BY 4.0, with the attribution above). No audio, no
transcripts, no AMI annotation files.

The manual pause annotations made for this project (Praat TextGrids of the clips sampled by
`scripts/06_annotation_sample.py`, with their `manifest.csv`) will be added under `data/pause_annotation/`, under
CC BY 4.0. The clips themselves are not: they can be cut again from the corpus with the manifest.
