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
