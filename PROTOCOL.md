# Protocol

Version 0.3, 11 December 2026. Version 0.1 was written after looking at the reference timing of the development
meetings (`results/v0`), before any audio was downloaded or analysed and before any model was trained on audio;
versions 0.2 and 0.3 followed two reviews of the design, before the pause annotation. Every change to a definition
below goes into the change log at the end, with its date and its reason. A test (`tests/test_events.py`) fails if a
parameter quoted in this file differs from the code.

## 1. Question

A robot or voice agent in a group conversation hears a silence. Using only what it has heard up to that moment:
can it tell whether the person who was speaking will go on (hold) or whether the floor is changing hands (shift),
and, if it is changing hands, who is about to take it?

What the recordings show is the transition: whether the floor passed to someone else. They do not show whether the
floor was open to anyone. When a speaker asks one person a question, the floor passes, but to that person, and a
robot that started talking would be taking their turn. The tasks below are about transitions; what they imply for
a robot is bounded in section 5 and analysed in section 8, and the rest is a limit of this design (section 10).

## 2. Data

- **Corpus.** AMI Meeting Corpus (CC BY 4.0): 170 meetings with reference timing, 99.4 hours, 189 speakers, mostly
  four people per meeting, recorded at three sites.
- **Reference timing.** Who spoke when, from the BUT Speech@FIT diarization setup (words only), pinned at commit
  `67c2d539` of `pyannote/AMI-diarization-setup`. It derives from the manual annotations v1.6.2.
- **Audio.** The headset mix (`Mix-Headset`, one 16 kHz mono file per meeting), from the copy on Hugging Face
  prepared by the diarizers project (`diarizers-community/ami`, configuration `ihm`), with the Edinburgh mirror as
  fallback. The copy keeps no meeting names: each meeting is identified against the reference timing, and every
  file's length is checked against the reference.
- **Transcripts and dialogue acts**, for the words system and the addressee analysis (sections 6 and 8): the AMI
  manual annotations v1.6.2, with word times from forced alignment. The addressee of a dialogue act is marked only
  in a small subset of meetings; how many of them are development meetings is checked before that analysis.
- **Partition.** The official Full-corpus-ASR split. It is speaker-disjoint (checked: no speaker appears in two
  splits). *Development* = train + dev (154 meetings). *Test* = 16 meetings, opened **once**, at the end, for every
  system including the baselines. No statistic, figure or parameter choice may use the test meetings before that.
  For the record, what has already touched them: the check that the partition is speaker-disjoint and the
  meeting-level metadata (length, number of speakers), which need all meetings; and the first corpus-wide look at
  same-speaker silences and event counts, which revealed the missing pauses before this rule was written. Every
  number reported in `results/` uses development meetings only.
- **Groups.** Meetings that share a speaker form a group (35 groups; 31 in development). Cross-validation,
  bootstrap intervals and any model selection work on whole groups, so a model is always tested on people it has
  never heard.
- **Meetings used.** Four-party meetings (147 development, 15 test), so that chance for the next speaker is 1/3
  everywhere.

## 3. From reference timing to inter-pausal units

The reference shows almost no silence shorter than one second inside a speaker's talk (3.6% of same-speaker
silences; `results/v0/same_speaker_pauses.csv`): forced alignment inside manually cut segments absorbs short
pauses into the words. Short pauses are therefore recovered from the audio, inside stretches where the reference
says that exactly one person is talking.

| parameter | value | meaning |
|---|---|---|
| `hop_s` | 0.010 | intensity is measured in 10 ms frames |
| `highpass_hz` | 80 | high-pass before measuring intensity |
| `level_quantile` | 0.95 | a speaker's speech level: this quantile of their solo frames (dB) |
| `drop_db` | 25 | a frame is silent if it is this far below the speech level |
| `floor_margin_db` | 6 | but the threshold is never closer than this to the background level |
| `min_pause_s` | 0.2 | a silent run this long is a pause |
| `min_sounding_s` | 0.05 | shorter bursts inside a silence do not end it |
| `min_trim_s` | 0.05 | silence at the edge of a reference segment is trimmed if this long |
| `guard_s` | 0.05 | frames this close to another speaker's speech are not analysed |

An **inter-pausal unit** (IPU) is a stretch of one person's speech without a pause. Same-speaker silences shorter
than `bridge_s` do not end an IPU.

### Validation of the pause detector

Task A rests on these pauses, so the detector is measured before it is used on all meetings. Its parameters (table
above) were set before any real audio was analysed; no annotated pause has been used to set them.

- **Sample** (`scripts/06_annotation_sample.py`). Continuous stretches in which the reference says that one
  person, and nobody else, is talking (other voices widened by `guard_s`), 6 to 25 s long, up to four per speaker,
  drawn with seed 0 from four pilot meetings (one development meeting per site plus one non-scenario meeting):
  52 clips, 8.4 minutes of speech, from 14 of the 15 pilot speakers (one never talks alone for as long as 6 s).
  The sample depends on the reference timing alone, not on what the detector found.
- **Annotation**, blind to the detector's output, by a phonetically trained annotator in Praat. The whole of each
  clip is annotated, including the stretches where the detector reports nothing, so that missed pauses can be
  counted: every interval of about 100 ms or more in which the person produces no speech sound, labelled `p`
  (silent), `b` (audible breath), `o` (someone else's sound, such as laughter, a cough or a backchannel like *mm*,
  or noise) or `x` (cannot tell; left out of the scores). Filled pauses, *mm* included, are speech when the person
  makes them: they end the pause. The full rules go into the sample folder (`ANNOTATION_RULES` in
  `annotation.py`).
- **Matching rule** (`scripts/07_score_annotation.py`), fixed before the annotation:
  1. pauses on both sides count from `min_pause_s` up; pauses closer than `edge_s` to a clip edge, or overlapping
     an `x` interval, are not scored as pauses (speech onsets and offsets at the edges of reference units are
     compared separately);
  2. a detected pause is *real* if annotated pauses cover at least `match_share` of it; an annotated pause is
     *found* if detected pauses cover at least `match_share` of it. A pause split in two around a breath is
     therefore neither missed nor false;
  3. start and end errors (detector minus annotation) come only from *matched pairs*: an annotated and a detected
     pause that overlap each other and no other pause, and that are real and found under rule 2;
  4. an annotated pause covered by two or more detected pauses is a *split*, a detected pause covering two or more
     annotated pauses is a *merge*; both are counted, and so are one-to-one overlaps that fail rule 2. None of them
     enters the boundary errors.
- **What is reported**: the counts behind every proportion; precision (detected pauses that are real) and recall
  (annotated pauses that are found), also by length and by label; for the start and the end of pauses separately,
  the median and the 90th percentile of the absolute error, since the median alone can hide badly placed
  boundaries; 95% intervals for all of these, resampling clips.
- **Criterion**: requirements set for this project, not standard values; the pilot checks whether the detector
  meets them. They apply to the point estimates.

| parameter | value | meaning |
|---|---|---|
| `per_speaker` | 4 | stretches drawn per speaker, at most |
| `min_clip_s` | 6 | shortest stretch drawn (s) |
| `max_clip_s` | 25 | longest stretch drawn (s) |
| `match_share` | 0.5 | share of a pause that must be covered by the other side (rule 2) |
| `edge_s` | 0.02 | pauses this close to a clip edge are not scored as pauses (s) |
| `min_precision` | 0.85 | criterion: detected pauses that are real |
| `min_recall` | 0.85 | criterion: annotated pauses that are found |
| `min_recall_short` | 0.75 | criterion: annotated pauses of 0.2 to 0.35 s that are found |
| `max_start_error_s` | 0.03 | criterion: median absolute error of the start of matched pauses (s) |
| `max_end_error_s` | 0.03 | criterion: median absolute error of the end of matched pauses (s) |

The pilot also plays a dozen detected pauses, as a first look for gross errors. They are drawn outside the
annotation clips, so nothing heard there can shape the measurement. If the detector meets the criterion, it is used
as it is. If not, it may be revised once, on the first sample: its parameters, or its input (each speaker's own
headset instead of the mix, if other people's sounds mask the pauses). The criterion is then applied to a second,
fresh sample drawn in the same way (seed 1, excluding the first clips), and that measurement is the one reported,
whatever it shows. Either way the criterion is applied to clips that were not used to set the detector. Every
revision goes into the change log.

## 4. Events

An event is the end of an IPU followed by silence from everyone. The decision time is `min_pause_s` after the
speaker stops.

| parameter | value | meaning |
|---|---|---|
| `bridge_s` | 0.2 | same-speaker silences shorter than this are bridged |
| `pre_window_s` | 2.0 | the current speaker must have spoken ... |
| `min_pre_speech_s` | 1.0 | ... at least this long in that window before the pause |
| `solo_pre_s` | 1.0 | and nobody else speaks in this last stretch |
| `max_gap_s` | 3.0 | if nobody speaks for longer than this, the event gets no label |
| `post_window_s` | 2.0 | the next speaker must speak ... |
| `min_post_speech_s` | 1.0 | ... at least this long in that window after the pause |
| `solo_post_s` | 1.0 | and alone in this first stretch |
| `floor_min_s` | 1.0 | an IPU this long counts as holding the floor (history features only) |

- **Loose label**: hold if the first person to speak after the silence is the same speaker, shift otherwise.
- **Clean label** (used for all primary results): the loose label, provided the three conditions on the next
  speaker hold. Events without a clean label are counted and reported by reason (`long_gap`, `short_next`,
  `overlap_next`), never silently dropped.

These definitions follow the usual practice for shift/hold events at mutual silences (Skantze 2017; Ekstedt &
Skantze 2022a) and are deliberately close to the gap events of Qi & Skantze (2026).

Floor transfers that happen in overlap, or after less than 0.2 s of silence, are outside this design: 56% of the
transfers in the reference timing (`results/v0/floor_transfers.csv`). They are counted, not modelled.

## 5. Tasks and scores

- **Task A, hold or shift**, on clean events: whether the floor passed to someone else. Primary score: balanced
  accuracy; also AUC.
- **Task B, next speaker**, on clean shifts. Score: top-1 accuracy among the three listeners.
- **Policy simulation** (derived from task A): for a decision rule, the share of holds in which the robot would have
  started to speak before the speaker resumed (cut-in rate), against the time it waits before taking the floor at
  shifts. The reference rule is a silence threshold between 0.2 and 2 s. Because only starts at holds count as
  cut-ins, the simulation is an upper bound on the robot's opportunities: at a shift after a question addressed to
  one person, starting to speak would also be taking someone else's turn. Section 8 repeats it with those shifts
  counted as cut-ins, where the addressee is known.

What a system may use: the audio, the words and the speech timing up to the decision time, and nothing after it.

## 6. Systems

All trained systems are logistic regressions on standardised features, with the regularisation fixed in advance
(C = 1 for up to 32 features, C = 0.1 above). No other tuning.

1. **No audio (the bar to beat).** Task A: majority class, and a regression on floor history (length of the IPU and
   of the turn so far, pauses already made in this turn, time since someone else held the floor, the speaker's
   share of recent speech, recent activity of the others). Task B: fixed rules (previous floor holder, last voice
   heard, most talkative) and a ranker on the floor history of each listener (`results/v0`).
2. **Words**, a lexical reference that keeps content apart from prosody: the manual transcript up to the decision
   time (only words that end before it), the last 20 words encoded by a frozen text encoder (RoBERTa base, mean of
   the last layer). The transcript is manual, so this is an upper bound on what speech recognition would give.
3. **Prosody**, from the last 2 s before the pause: final F0 level and slope (semitones relative to the speaker's
   median so far), F0 range, final intensity drop and slope, final lengthening (below), the length of the final
   voiced stretch (a duration cue that needs no transcript), and speaking rate from intensity peaks.

   *Final lengthening* is measured on the last word before the pause, as in corpus studies of utterance-final
   words (Seifart et al. 2021): its duration relative to the duration expected for that word from its length and
   the local speech rate. The word starts where the forced alignment puts it and ends at the speech offset found by
   the detector, because the reference end can include part of the pause. Length is the number of phones in the
   CMU Pronouncing Dictionary (letters for words missing from it). Local speech rate is phones per second of speech
   over the same speaker's preceding words in the 2 s before the last word, pauses excluded. The expected log
   duration comes from a linear regression on log length and log local rate, fitted on words that are not followed
   by a pause, in the training groups of each fold; the feature is observed minus expected log duration. The
   transcript supplies only word boundaries and phone counts, not the words as predictors. The feature indicates
   lengthening of the last word as a whole. It does not isolate the final rhyme, where phrase-final
   lengthening concentrates together with the main-stress syllable (Turk & Shattuck-Hufnagel 2007), and it
   measures the cue without manipulating it.
4. **Self-supervised speech representations** (WavLM Base+), averaged over the last 0.5 s before the pause; the
   layer is chosen by cross-validation on development groups only.
5. **Codec tokens**: the code vectors of Mimi and of EnCodec (24 kHz), averaged over the last 0.5 s before the
   pause, for each codebook separately and for the first k codebooks together.
6. **Combinations**: floor history plus each of the others; words + prosody; words + prosody + codec tokens.

## 7. Comparisons and what will count as a finding

Development results are cross-validated over groups (5 folds). Intervals and differences come from a paired
bootstrap that resamples groups (2,000 resamples, 95%). The confirmatory comparisons are:

1. prosody against floor history, and floor history + prosody against floor history alone (task A);
2. words + prosody against words alone (task A): does prosody add to the words?
3. the best codec configuration against prosody (task A);
4. words + prosody + the best codec configuration against words + prosody (task A): do the tokens carry anything
   that the words and the measured prosody do not?
5. the first Mimi codebook against the first eight together (task A): where in the residual hierarchy the cue is;
6. the audio systems against the floor-history ranker (task B).

A difference counts as a finding only if its interval excludes zero on development data **and** it has the same
sign on the test meetings. Everything else is reported as exploratory and labelled so.

## 8. Planned analyses

**Prosody or words?** A system that reads codec tokens or speech representations also hears the words, so a gain
in prediction is not yet a prosodic cue. Besides comparisons 2 and 4:

- *Perturbations* of the last 2 s before the pause, applied before the audio is encoded, for systems trained on
  unmodified audio: (a) F0 flattened to the speaker's median by PSOLA resynthesis; (b) low-pass filtering at
  400 Hz, which removes the words and keeps melody and rhythm; (c) PSOLA resynthesis without modification, as a
  control for resynthesis artefacts. A drop under (a) larger than under (c) means that the system uses the pitch
  contour; accuracy above chance under (b) means that it can use prosody without the words. Filtered speech is far
  from the training data, so a drop under (b) is weak evidence on its own. The method follows Ekstedt & Skantze
  (2022b) for neural turn-taking models and de Ruiter, Mitterer & Enfield (2006) for listeners.
- *Turn-final prosody, codebook by codebook*: linear probes on each codebook's code vectors (last 0.5 s) predicting
  the measured final F0 slope, final lengthening and final intensity drop (R² across groups), as in Lost in
  tokenization.

**What the probes can and cannot show.** A probe shows that a cue can be read from a representation, not that a
system uses it to decide. For pitch, perturbation (a) tests use. For duration, this version tests recoverability
only: no manipulation of duration is among the planned analyses, so the results will say how much of the final
lengthening the representations keep, not whether any system relies on it in the turn decision.

**Allocated shifts.** On the meetings where the dialogue acts mark the addressee (development meetings only; any
test meetings among them wait for the final evaluation): how often the next speaker is the addressee of the last
act before the pause; tasks A and B scored separately for shifts after an act addressed to one person and for the
others; and the policy simulation with starts at those shifts counted as cut-ins.

## 9. Exploratory analyses

Cues from the listeners' own microphones before they take the floor (audible in-breaths, cf. Ishii et al. 2016);
results by site and by pause length; loose labels; sensitivity to `drop_db` (20, 30) and `min_pause_s` (0.3).

A manipulation of duration, kept apart from the planned analyses: the last word shortened to its expected
duration by PSOLA time-scaling, and the change in predictions measured. It alters the timing of the whole word, not
only its final lengthening, so a change could not be attributed to final lengthening alone.

## 10. Limits of this design

- Human-human meetings stand in for a group with a robot in it. A shift shows that the floor passed to someone
  else, not that it was open to anyone, and a hold does not show that it was closed. Whether a robot may speak at a
  given moment needs evidence that these recordings do not contain: listeners' judgements, or a study with a robot
  in the group.
- Decisions at silences only: overlapped and very fast transfers are not covered (section 4).
- Segment boundaries come from forced alignment, pauses from an intensity threshold on a mix of close-talking
  microphones. The detector is measured against manual annotation (section 3); the reference boundaries are not.
- The words come from manual transcripts, which a robot would not have. Prosody and words are never fully
  separable: the analyses of section 8 give converging evidence, not a clean partition.
- For duration, the design shows how much of the final lengthening the representations keep, not whether a system
  uses it in the turn decision; that would need a further control (section 9).
- One corpus, English, many non-native speakers, a design-team scenario in 138 of the 170 meetings.

## Change log

- **0.1** (11 December 2026). First version.
- **0.2** (11 December 2026, after a review of the design, before any audio was analysed). (1) Shifts are
  described as transitions, not as an open floor; the policy simulation is an upper bound on a robot's
  opportunities, and shifts after an act addressed to one person are analysed apart where the addressee is marked
  (sections 1, 5, 8). (2) A words system, two confirmatory comparisons that keep prosody apart from the words,
  perturbation tests and per-codebook probes of turn-final prosody (sections 6 to 8). (3) The pause detector is
  measured against blind manual annotation, with a criterion fixed in advance; the listening check stays as a
  first look (section 3).
- **0.3** (11 December 2026, after a second review, before the annotation). The criterion judges the start and the
  end of pauses separately; the 90th percentile of the errors is reported, with counts and intervals; the matching
  rule is written out in full; the listening check draws its pauses outside the annotation clips (section 3). Final
  lengthening is defined as the relative duration of the last word; its probes count as evidence of
  recoverability, not of use, and a manipulation of duration moves to the exploratory analyses (sections 6, 8 to
  10).
- **0.3.1** (11 December 2026). The audio comes from the copy on Hugging Face, because the Edinburgh server
  answered with errors; same files, identified meeting by meeting (section 2). No definition changes.
- **0.3.2** (11 December 2026, before the annotation). Annotation rule made explicit after the listening check: an
  *mm* by the person is speech and ends the pause; the same sound from someone else, while the person is silent,
  belongs to a pause labelled `o` (section 3).
