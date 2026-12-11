# Whose turn?

**When may a robot speak in a group? Turn-taking decisions at pauses in multi-party conversation, from prosody
to codec tokens.**

A voice agent in a one-to-one conversation mostly has to work out when its partner has finished. A robot standing
with a group of people has a harder problem. When the person who is talking falls silent, the floor may still be
theirs, it may be passing to one of several other people, or it may be open. Waiting for a long silence makes the
robot slow, and it still cuts into speakers who pause to think. People manage gaps of a few hundred milliseconds
because they predict the end of a turn from how it is said (Sacks et al. 1974; Levinson & Torreira 2015).

This project studies that decision on recordings of four-party meetings, using only what a listener has at the
moment of the silence.

> **Status (11 December 2026): work in progress.** The data layer, the event definitions, the protocol and the
> no-audio baselines for one of the two tasks are done and tested. Nothing in this repository has used audio from
> real meetings yet. The results below come from speech timing alone.

## Research questions

1. **Hold or shift.** At a silence in a four-party meeting, how well do the last two seconds of speech tell whether
   the speaker will go on? Compared: conversational bookkeeping with no audio, the classical prosodic cues (final
   pitch movement, final lengthening, intensity), self-supervised speech representations, and neural-codec tokens.
2. **Where in the codec.** Speech language models such as Moshi listen through codec tokens. Do those tokens keep
   the turn-final cues, and in which codebooks of the residual hierarchy? This continues
   [Lost in tokenization](https://github.com/iolefassari/lost-in-tokenization), which asks the same question about
   lexical stress.
3. **Who is next.** When the floor changes hands, which of the listeners takes it? How far does bookkeeping go, and
   does audio add anything?
4. **What it buys a robot.** For a tolerated rate of cut-ins, how much sooner than a fixed silence threshold could
   a robot take the floor?

The definitions, the systems to compare and what will count as a finding are fixed in [`PROTOCOL.md`](PROTOCOL.md),
written before any audio was touched.

## Data

The [AMI Meeting Corpus](https://groups.inf.ed.ac.uk/ami/corpus/overview.shtml) (CC BY 4.0): 170 meetings with reference timing,
99.4 hours, 189 speakers, four people in most meetings, three recording sites, many non-native speakers of English.
"Who spoke when" comes from the diarization references of BUT Speech@FIT (Landini et al. 2022), which derive from
the manual word-level annotation. See [`data/README.md`](data/README.md).

Three properties of these data shape the whole design. The statistics below use the 154 development meetings; the
16 test meetings are kept for the final evaluation (the partition check, which needs every speaker list, is the
exception).

**The official partition is speaker-disjoint.** No speaker appears in two of train, dev and test. Inside the
development set, meetings that share a speaker are grouped (31 groups), and every cross-validation fold and
bootstrap resample works on whole groups: a model is always tested on people it has never heard.

**The reference timing hides short pauses.** Only 3.6% of the silences between one speaker's consecutive segments
are shorter than one second, and 0.7% are shorter than half a second (left panel). The word times come from forced
alignment inside manually cut segments, and short pauses are absorbed into the words. Yet pauses of a few hundred
milliseconds inside a turn are common in conversation (Heldner & Edlund 2010), and they are exactly the cases in
which a robot must *not* start talking. Taken from the reference alone, the "holds" would be only the long,
easy ones: their median silence is 1.40 s, against 0.69 s before a change of speaker. Short pauses therefore have
to be recovered from the audio (`src/whoseturn/pauses.py`), and that detector has to be checked by ear before it
is trusted.

![reference timing](results/v0/fig_reference_timing.png)

**Most changes of speaker leave no silence to act on.** Of 28,247 floor transfers in the development meetings,
49% start in overlap and 7% follow the previous speaker by less than 0.2 s (right panel). A decision taken at a
silence can only ever cover the remaining 44%. (With short pauses hidden, some of these "overlaps" are onsets inside
a pause of the current speaker, so the share of overlap is an upper bound.)

## Tasks

An **event** is the end of a stretch of speech (an inter-pausal unit) that is followed by 0.2 s of silence from
everyone. The speaker must have talked for at least 1 s of the last 2 s, alone in the last second. At that moment:

- **Task A, hold or shift.** Will the same person go on, or will someone else take the floor?
- **Task B, next speaker.** If the floor changes hands, which of the three listeners takes it?

A label is *clean* when the next speaker talks for at least 1 s of the following 2 s, alone in the first second,
and starts within 3 s. Events without a clean label are counted by reason, not dropped silently. These definitions
are close to those of Ekstedt & Skantze (2022) and Qi & Skantze (2026).

## Results so far: what bookkeeping alone predicts (no audio)

Task B hardly depends on the hidden pauses (a change of speaker after a silence is visible in the reference), so
it can already be measured on the reference timing: 4,226 clean floor transfers in the 147 four-party development
meetings (30 groups of speakers).

![next speaker baselines](results/v0/fig_next_speaker_baselines.png)

| system (sees only who spoke when, up to the silence) | top-1 accuracy | 95% interval |
|---|---|---|
| chance (three listeners) | 0.33 | |
| the most talkative listener so far | 0.50 | 0.46 – 0.55 |
| the previous floor holder | 0.56 | 0.53 – 0.58 |
| the most talkative listener in the last 60 s | 0.56 | 0.53 – 0.59 |
| the listener whose voice was heard last | 0.57 | 0.54 – 0.60 |
| logistic ranker on floor history, tested on unseen speakers | **0.59** | 0.56 – 0.62 |

Intervals resample groups of speakers, not events. The ranker beats the best fixed rule by 0.02 (interval 0.01 to
0.03). So a listener who only keeps track of who has been talking already picks the next speaker six times out of
ten. This is the bar: prosody or codec tokens add information about who is next only if they beat 0.59 on the same
events.

For task A no number is reported yet, on purpose: with the short pauses missing, any hold/shift score computed
from the reference timing would describe an easier problem than the real one.

Tables: [`results/v0/`](results/v0).

## What comes next

- [x] Reference timing loaded and checked; partition verified speaker-disjoint
- [x] Short pauses found to be missing from the reference; pause detector written and tested on synthetic audio
- [x] Event definitions and protocol fixed (v0.1)
- [x] No-audio baselines for the next speaker (development meetings)
- [ ] **Pilot**: pause detector on four development meetings (one per site, one non-scenario), checked by listening
- [ ] Pauses and events for all development meetings; no-audio baseline for hold/shift; silence-threshold curve
- [ ] Prosodic features; self-supervised features; codec tokens per codebook (reusing the codec wrappers and the
      probing code of Lost in tokenization)
- [ ] Final evaluation on the test meetings, once

For calibration: on a recent corpus of podcasts and roundtables, people asked what would follow a gap chose hold
or shift correctly 64.0% of the time on average and 70.1% by majority vote, and two voice-activity-projection
models reached 66.5% and 67.9% (Qi & Skantze 2026; balanced classes). Scores far above that on a similar task would
be a reason to look for a leak, not to celebrate.

## How the evaluation is kept honest

- **Unseen speakers everywhere**: groups of meetings that share no speaker; folds and bootstrap resamples on groups.
- **Test meetings opened once**, at the end, for all systems including the baselines.
- **A no-audio baseline as the bar**: an audio model has to beat conversational bookkeeping before any cue is said
  to carry information.
- **Only the past**: a test checks that changing what happens after the decision time changes no feature.
- **Protocol before results**: definitions and confirmatory comparisons are written down in `PROTOCOL.md`; a test
  fails if a parameter quoted there differs from the code.

## Repository layout

```
PROTOCOL.md          definitions, systems, comparisons; change log
data/README.md       where the data come from, licences, what is and is not redistributed
src/whoseturn/
  references.py      reference timing at a pinned commit, official partition, speaker-disjoint groups
  intervals.py       inter-pausal units and fast activity queries
  events.py          pause events, labels, floor-history features, candidates for the next speaker
  stats.py           same-speaker silences, floor transfer offsets
  pauses.py          short pauses from audio (intensity threshold inside single-speaker stretches)
  audio.py           download with resume and length check, reading
  baselines.py       no-audio baselines, group bootstrap
  plotting.py        one style for all figures
scripts/01-05        references → description → next-speaker baselines → audio download → pause detection
notebooks/           Colab notebook for the pilot, with a listening check
results/v0/          tables and figures from the reference timing (development meetings)
tests/               hand-built timelines with known answers, synthetic audio, a local download server
```

## Running it

```bash
pip install -e ".[dev]"
pytest -q                                   # offline, a few seconds
python scripts/01_get_references.py         # a few MB of text from GitHub
python scripts/02_describe_references.py    # results/v0: partition, pauses, floor transfers
python scripts/03_next_speaker_baselines.py # results/v0: task B without audio

python scripts/04_download_audio.py         # pilot: four meetings, about 170 MB
python scripts/05_detect_pauses.py          # runs/pilot: pauses, refined units, events
```

On Colab: [`notebooks/whose_turn_pilot.ipynb`](notebooks/whose_turn_pilot.ipynb). No GPU is needed for these steps.

## Limitations

- Human-human meetings stand in for a group with a robot in it. A shift shows that the floor was open; a hold does
  not show that it was closed.
- Decisions at silences only: overlapped and very fast transfers, more than half of all transfers here, are counted
  but not modelled.
- Reference boundaries come from forced alignment, and pauses will come from an intensity threshold on a mix of
  close-talking microphones. Neither is exact; the pause detector is validated by listening before use.
- One corpus, English, a design-team scenario in 138 of the 170 meetings. The annotation-only results use the
  coarse reference segments; they will be recomputed on the refined timeline.

## Related work

- Sacks, Schegloff & Jefferson (1974). A simplest systematics for the organization of turn-taking for conversation.
  *Language* 50(4).
- Heldner & Edlund (2010). Pauses, gaps and overlaps in conversations. *Journal of Phonetics* 38(4).
- Gravano & Hirschberg (2011). Turn-taking cues in task-oriented dialogue. *Computer Speech & Language* 25(3).
- Levinson & Torreira (2015). Timing in turn-taking and its implications for processing models of language.
  *Frontiers in Psychology* 6:731.
- Skantze (2017). Towards a general, continuous model of turn-taking in spoken dialogue using LSTM recurrent neural
  networks. SIGDIAL. Skantze (2021). Turn-taking in conversational systems and human-robot interaction: a review.
  *Computer Speech & Language* 67.
- Ekstedt & Skantze (2022). Voice Activity Projection: self-supervised learning of turn-taking events. Interspeech.
  [arXiv:2205.09812](https://arxiv.org/abs/2205.09812)
- Elmers, Inoue, Lala & Kawahara (2025). Triadic multi-party voice activity projection for turn-taking in spoken
  dialogue systems. Interspeech. [arXiv:2507.07518](https://arxiv.org/abs/2507.07518). Three-party, Japanese.
- Qi & Skantze (2026). AVCC: audio-visual conversation corpus for turn-taking prediction with a human benchmark.
  [arXiv:2611.13957](https://arxiv.org/abs/2611.13957). Two- and three-party videos; hold/shift and next speaker
  at gaps, with human judgements.
- Dielmann, Garau & Bourlard (2010). Floor holder detection and end of speaker turn prediction in meetings.
  Interspeech. AMI, dynamic Bayesian networks.
- Fukuda et al. (2026). Evaluating large language models abilities for addressee, turn-change, and next speaker
  prediction in meetings. [arXiv:2606.17542](https://arxiv.org/abs/2606.17542). AMI, ten meetings, utterance level,
  with transcripts.
- Ishii, Otsuka, Kumano & Yamato (2016). Using respiration to predict who will speak next and when in multiparty
  meetings. *ACM Transactions on Interactive Intelligent Systems* 6(2).
- Udupa, Watanabe, Schwarz & Černocký (2025). Streaming endpointer for spoken dialogue using neural audio codecs
  and label-delayed training. [arXiv:2506.07081](https://arxiv.org/abs/2506.07081). Codec features for endpointing
  in two-party task-oriented dialogue; no analysis of prosodic cues or of single codebooks.
- Défossez et al. (2024). Moshi: a speech-text foundation model for real-time dialogue.
  [arXiv:2410.00037](https://arxiv.org/abs/2410.00037)
- Carletta et al. (2006). The AMI meeting corpus: a pre-announcement. MLMI 2005, Springer.
  Landini, Profant, Diez & Burget (2022). Bayesian HMM clustering of x-vector sequences (VBx) in speaker
  diarization. [arXiv:2012.14952](https://arxiv.org/abs/2012.14952) (source of the reference timing).

Where this project sits: decisions at pauses in **four-party** meetings; a **no-audio baseline** as the bar; cues
compared in **interpretable form** (prosody) and in the form speech models actually consume (**codec tokens, by
codebook**); speakers never shared between training and testing.

## Licence

Code: MIT. The tables in `results/` derive from the AMI Meeting Corpus (CC BY 4.0, AMI Consortium / University of
Edinburgh) and are released under CC BY 4.0. No audio and no original annotation files are redistributed here.
