# Protocol

Version 0.1, written on 11 December 2026: after looking at the reference timing of the development meetings
(`results/v0`), before any audio was downloaded and before any model was trained on audio. From here on, every
change to a definition below goes into the change log at the end, with its date and its reason. A test
(`tests/test_events.py`) fails if a parameter quoted in this file differs from the code.

## 1. Question

A robot or voice agent in a group conversation hears a silence. Using only what it has heard up to that moment:
can it tell whether the person who was speaking will go on (hold) or whether the floor is changing hands (shift),
and, if it is changing hands, who is about to take it?

## 2. Data

- **Corpus.** AMI Meeting Corpus (CC BY 4.0): 170 meetings with reference timing, 99.4 hours, 189 speakers, mostly
  four people per meeting, recorded at three sites.
- **Reference timing.** Who spoke when, from the BUT Speech@FIT diarization setup (words only), pinned at commit
  `67c2d539` of `pyannote/AMI-diarization-setup`. It derives from the manual annotations v1.6.2.
- **Audio.** The headset mix (`Mix-Headset`, one 16 kHz mono file per meeting).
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

Before the detector is run on all meetings it is checked on four development meetings (one per site plus one
non-scenario meeting): a stratified sample of the pauses it finds is listened to, and the share of real pauses is
reported. If its parameters change after that check, the change is logged below.

An **inter-pausal unit** (IPU) is a stretch of one person's speech without a pause. Same-speaker silences shorter
than `bridge_s` do not end an IPU.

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
Skantze 2022) and are deliberately close to the gap events of Qi & Skantze (2026).

Floor transfers that happen in overlap, or after less than 0.2 s of silence, are outside this design: 56% of the
transfers in the reference timing (`results/v0/floor_transfers.csv`). They are counted, not modelled.

## 5. Tasks and scores

- **Task A, hold or shift**, on clean events. Primary score: balanced accuracy; also AUC.
- **Task B, next speaker**, on clean shifts. Score: top-1 accuracy among the three listeners.
- **Policy simulation** (derived from task A): for a decision rule, the share of holds in which the robot would have
  started to speak before the speaker resumed (cut-in rate), against the time it waits before taking the floor at
  shifts. The reference rule is a silence threshold between 0.2 and 2 s.

What a system may use: the audio and the speech timing up to the decision time, and nothing after it.

## 6. Systems

All trained systems are logistic regressions on standardised features, with the regularisation fixed in advance
(C = 1 for up to 32 features, C = 0.1 above). No other tuning.

1. **No audio (the bar to beat).** Task A: majority class, and a regression on floor history (length of the IPU and
   of the turn so far, pauses already made in this turn, time since someone else held the floor, the speaker's
   share of recent speech, recent activity of the others). Task B: fixed rules (previous floor holder, last voice
   heard, most talkative) and a ranker on the floor history of each listener (`results/v0`).
2. **Prosody**, from the last 2 s before the pause: final F0 level and slope (semitones relative to the speaker's
   median so far), F0 range, final intensity drop and slope, length of the final voiced stretch as a proxy for
   final lengthening, and speaking rate from intensity peaks.
3. **Self-supervised speech representations** (WavLM Base+), averaged over the last 0.5 s before the pause; the
   layer is chosen by cross-validation on development groups only.
4. **Codec tokens**: the code vectors of Mimi and of EnCodec (24 kHz), averaged over the last 0.5 s before the
   pause, for each codebook separately and for the first k codebooks together.
5. **Each audio system plus floor history**, to see what audio adds to bookkeeping.

## 7. Comparisons and what will count as a finding

Development results are cross-validated over groups (5 folds). Intervals and differences come from a paired
bootstrap that resamples groups (2,000 resamples, 95%). The confirmatory comparisons are:

1. prosody against floor history, and floor history + prosody against floor history alone (task A);
2. the best codec configuration against prosody (task A);
3. the first Mimi codebook against the first eight together (task A): where in the residual hierarchy the cue is;
4. the audio systems against the floor-history ranker (task B).

A difference counts as a finding only if its interval excludes zero on development data **and** it has the same
sign on the test meetings. Everything else is reported as exploratory and labelled so.

## 8. Exploratory analyses

Cues from the listeners' own microphones before they take the floor (audible in-breaths, cf. Ishii et al. 2016);
results by site and by pause length; loose labels; sensitivity to `drop_db` (20, 30) and `min_pause_s` (0.3).

## 9. Limits of this design

- Human-human meetings stand in for a group with a robot in it: a shift shows that the floor was open; a hold
  does not show that it was closed.
- Decisions at silences only: overlapped and very fast transfers are not covered (section 4).
- Segment boundaries come from forced alignment, pauses from an intensity threshold on a mix of close-talking
  microphones; both are checked by listening on a sample, neither is perfect.
- One corpus, English, many non-native speakers, a design-team scenario in 138 of the 170 meetings.

## Change log

- **0.1** (11 December 2026). First version.
