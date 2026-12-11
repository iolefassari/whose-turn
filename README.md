# Whose turn?

**When may a robot speak in a group? Turn-taking decisions at pauses in multi-party conversation, from prosody
to codec tokens.**

A voice agent in a one-to-one conversation mostly has to work out when its partner has finished. A robot standing
with a group of people has a harder problem. When the person who is talking falls silent, the floor may still be
theirs, it may be passing to one of several other people, or it may be open. Waiting for a long silence makes the
robot slow, and it still cuts into speakers who pause to think. People manage gaps of a few hundred milliseconds
because they predict the end of a turn before it comes, from what is being said and how (Sacks et al. 1974;
de Ruiter et al. 2006; Levinson & Torreira 2015).

This project studies what a listener can tell at the moment of the silence, on recordings of four-party
meetings: whether the floor will pass, and to whom. The robot is the motivation. The recordings show transitions
between people; what those transitions allow a robot is something they can bound, not settle.

> **Status (11 December 2026): work in progress.** The data layer, the event definitions, the protocol and the
> no-audio baselines for one of the two tasks are done and tested. Nothing in this repository has used audio from
> real meetings yet. The results below come from speech timing alone. Next: the pilot, in which the pause detector
> is measured against manual annotation.

## Research questions

1. **Hold or shift.** At a silence in a four-party meeting, how well do the last two seconds of speech tell whether
   the speaker will go on? Compared: conversational bookkeeping with no audio, the words said so far, the classical
   prosodic cues (final pitch movement, final lengthening, intensity), self-supervised speech representations, and
   neural-codec tokens.
2. **Where in the codec, and is it prosody?** Speech language models such as Moshi listen through codec tokens. Do
   those tokens keep the turn-final prosodic cues, and in which codebooks of the residual hierarchy? Tokens carry
   the words too, so a gain in prediction counts as prosodic only if it survives the tests described under
   [Prosody or words?](#prosody-or-words). This continues
   [Lost in tokenization](https://github.com/iolefassari/lost-in-tokenization), which asks the same question about
   lexical stress.
3. **Who is next.** When the floor changes hands, which of the listeners takes it? How far does bookkeeping go, and
   does audio add anything?
4. **What it could buy a robot.** If a robot started to speak wherever a model predicts a shift, how often would it
   cut into a speaker who was going on, and how much sooner would it start than with a fixed silence threshold?
   This is an upper bound on the robot's opportunities (see [below](#a-shift-is-a-transition-not-an-invitation)).

The definitions, the systems to compare and what will count as a finding are fixed in [`PROTOCOL.md`](PROTOCOL.md),
first written before any audio was touched; every later change is in its change log.

## Data

The [AMI Meeting Corpus](https://groups.inf.ed.ac.uk/ami/corpus/overview.shtml) (CC BY 4.0): 170 meetings with
reference timing, 99.4 hours, 189 speakers, four people in most meetings, three recording sites, many non-native
speakers of English.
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
to be recovered from the audio (`src/whoseturn/pauses.py`), and that detector has to be measured against manual
annotation before it is trusted.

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
are close to those of Ekstedt & Skantze (2022a) and Qi & Skantze (2026).

### A shift is a transition, not an invitation

The labels record whether the floor passed to someone else, not whether it was open to anyone. If the speaker asks
"Anna, what do you think?", the floor passes, but to Anna: a robot that took it would be taking her turn. Where the
AMI dialogue acts mark the addressee (a small subset of meetings), shifts after an act addressed to one person are
analysed apart, and in the robot simulation they count as cut-ins. When a robot may actually speak is a question
these recordings can motivate but not settle: it needs listeners' judgements or a study with a robot in the group.

### Prosody or words?

A model that reads codec tokens or speech representations also hears the words, and the words go a long way:
listeners anticipate the end of a turn just as well when its pitch is flattened, but not when the words are
filtered out (de Ruiter, Mitterer & Enfield 2006). A gain from tokens is attributed to prosody only through three
analyses fixed in the protocol:

- a **words** system (the manual transcript up to the pause) and nested comparisons: words; words + prosody;
  words + prosody + tokens;
- **perturbations** of the audio before it is encoded: pitch flattened; low-pass filtered, so that melody and
  rhythm stay and the words go; unmodified resynthesis as a control. Ekstedt & Skantze (2022b) used this kind of
  test on voice-activity-projection models;
- **probes** that read the turn-final pitch movement, the lengthening of the last word and the intensity drop
  directly from each codebook.

Duration is measured, not manipulated: final lengthening is the duration of the last word relative to what its
length and the local speech rate predict, as in corpus studies of utterance-final words (Seifart et al. 2021). The
probes will therefore show how much of it the representations keep, not whether a model uses it to decide; a
manipulation of duration is left to a separate, exploratory experiment.

Codec features have already been used to detect the end of a turn (Udupa et al. 2025). What is new here is the
analysis codebook by codebook, in multi-party talk, against interpretable prosody; a codebook that loses the cues
would be a result, not a failure.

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
- [x] Event definitions and protocol fixed (v0.2)
- [x] No-audio baselines for the next speaker (development meetings)
- [ ] **Pilot**: pause detector on four development meetings (one per site, one non-scenario), first listening check
- [ ] **Pause detector measured**: 52 clips annotated blind in Praat; precision, recall, start and end errors
      against the requirements fixed in `PROTOCOL.md`
- [ ] **Task A without audio**: pauses and events for all development meetings; floor-history and words baselines;
      silence-threshold curve
- [ ] **Task A with audio**: prosodic features, then codec tokens codebook by codebook (reusing the codec wrappers
      and probes of Lost in tokenization), with the perturbation tests; then self-supervised features
- [ ] Later: task B with audio; allocated shifts on the meetings with addressee labels; final evaluation on the
      test meetings, once

For orientation, not as a ceiling: on a recent corpus of podcasts and roundtables, people asked what would follow
a gap chose hold or shift correctly 64.0% of the time on average and 70.1% by majority vote, and two
voice-activity-projection models reached 66.5% and 67.9% (Qi & Skantze 2026; balanced classes). The corpus, the
choice of events and what listeners and models get to hear all change how hard the task is, so these figures do not
bound what is possible here. A score far above them would be a reason to re-check the event definitions and the
splits for leaks, nothing more.

## How the evaluation is kept honest

- **Unseen speakers everywhere**: groups of meetings that share no speaker; folds and bootstrap resamples on groups.
- **Test meetings opened once**, at the end, for all systems including the baselines.
- **A no-audio baseline as the bar**: an audio model has to beat conversational bookkeeping before any cue is said
  to carry information, and the words before it is said to carry prosody.
- **The pause detector is measured, not assumed**: against blind manual annotation of continuous clips, with the
  requirements and the matching rule written in `PROTOCOL.md` before anyone annotates; start and end errors judged
  separately, with their 90th percentile; measured on clips never used to set the detector.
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
  annotation.py      sample for manual annotation, Praat TextGrids, detector scores against the annotation
  audio.py           download with resume and length check, reading
  baselines.py       no-audio baselines, group bootstrap
  plotting.py        one style for all figures
scripts/01-07        references → description → next-speaker baselines → audio download → pause detection
                     → sample for annotation → detector scores
notebooks/           Colab notebook for the pilot: listening check and the sample for annotation
results/v0/          tables and figures from the reference timing (development meetings)
tests/               hand-built timelines and a clip with known answers, synthetic audio, a local download server
```

## Running it

```bash
pip install -e ".[dev]"
pytest -q                                   # offline, a few seconds
python scripts/01_get_references.py         # a few MB of text from GitHub
python scripts/02_describe_references.py    # results/v0: partition, pauses, floor transfers
python scripts/03_next_speaker_baselines.py # results/v0: task B without audio

python scripts/04_download_audio.py         # pilot: four meetings (about 1 GB downloaded, 170 MB kept)
python scripts/05_detect_pauses.py          # runs/pilot: pauses, refined units, events
python scripts/06_annotation_sample.py      # runs/pilot/annotation: clips and empty TextGrids for Praat
python scripts/07_score_annotation.py       # after the annotation: detector scores and the criterion
```

On Colab: [`notebooks/whose_turn_pilot.ipynb`](notebooks/whose_turn_pilot.ipynb). No GPU is needed for these steps.

## Limitations

- Human-human meetings stand in for a group with a robot in it. A shift shows that the floor passed to someone
  else, not that it was open to anyone; a hold does not show that it was closed. Whether a robot may speak at a
  given moment needs listeners' judgements or a study with a robot in the group.
- Decisions at silences only: overlapped and very fast transfers, more than half of all transfers here, are counted
  but not modelled.
- Reference boundaries come from forced alignment, and pauses will come from an intensity threshold on a mix of
  close-talking microphones. Neither is exact; the pause detector is measured against manual annotation before use.
- The words come from manual transcripts, which a robot would not have, and prosody and words are never fully
  separable: the attribution analyses give converging evidence, not a clean split.
- For duration, the design shows how much of the final lengthening the representations keep, not whether a model
  uses it in the turn decision.
- One corpus, English, a design-team scenario in 138 of the 170 meetings. The annotation-only results use the
  coarse reference segments; they will be recomputed on the refined timeline.

## Related work

- Sacks, Schegloff & Jefferson (1974). A simplest systematics for the organization of turn-taking for conversation.
  *Language* 50(4).
- de Ruiter, Mitterer & Enfield (2006). Projecting the end of a speaker's turn: a cognitive cornerstone of
  conversation. *Language* 82(3). Flattened pitch against low-pass filtered speech, with listeners.
- Turk & Shattuck-Hufnagel (2007). Multiple targets of phrase-final lengthening in American English words.
  *Journal of Phonetics* 35. Final lengthening falls on the final rhyme and on the main-stress syllable.
- Heldner & Edlund (2010). Pauses, gaps and overlaps in conversations. *Journal of Phonetics* 38(4).
- Gravano & Hirschberg (2011). Turn-taking cues in task-oriented dialogue. *Computer Speech & Language* 25(3).
- Levinson & Torreira (2015). Timing in turn-taking and its implications for processing models of language.
  *Frontiers in Psychology* 6:731.
- Skantze (2017). Towards a general, continuous model of turn-taking in spoken dialogue using LSTM recurrent neural
  networks. SIGDIAL. Skantze (2021). Turn-taking in conversational systems and human-robot interaction: a review.
  *Computer Speech & Language* 67.
- Seifart et al. (2021). The extent and degree of utterance-final word lengthening in spontaneous speech from 10
  languages. *Linguistics Vanguard* 7(1). [doi:10.1515/lingvan-2019-0063](https://doi.org/10.1515/lingvan-2019-0063).
  Word durations with controls for word length and local speech rate.
- Ekstedt & Skantze (2022a). Voice Activity Projection: self-supervised learning of turn-taking events. Interspeech.
  [arXiv:2205.09812](https://arxiv.org/abs/2205.09812)
- Ekstedt & Skantze (2022b). How much does prosody help turn-taking? Investigations using voice activity projection
  models. SIGDIAL. [ACL Anthology](https://aclanthology.org/2022.sigdial-1.51/). Perturbs the input audio to see
  which prosodic cues a model uses.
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
codebook**); **words kept apart from prosody** by nested comparisons and perturbations; speakers never shared
between training and testing.

## Licence

Code: MIT. The tables in `results/` derive from the AMI Meeting Corpus (CC BY 4.0, AMI Consortium / University of
Edinburgh) and are released under CC BY 4.0. No audio and no original annotation files are redistributed here.
