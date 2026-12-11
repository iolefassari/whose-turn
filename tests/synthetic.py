"""A synthetic meeting in which every silence is known."""
import numpy as np
import pandas as pd

SR = 16_000


def voice(t0, t1, f0, level_db=-20.0):
    """A harmonic 'voice' between t0 and t1 (seconds) at roughly the given RMS level."""
    t = np.arange(int(t0 * SR), int(t1 * SR)) / SR
    x = sum(np.sin(2 * np.pi * f0 * h * t) / h for h in range(1, 9))
    return int(t0 * SR), (x / np.sqrt(np.mean(x ** 2)) * 10 ** (level_db / 20)).astype(np.float32)


def build_meeting(name="M", a="A", b="B"):
    """Returns (waveform, reference segments). Speaker a: 120 Hz voice; speaker b: 210 Hz voice."""
    rng = np.random.default_rng(0)
    wav = (rng.standard_normal(20 * SR) * 10 ** (-62 / 20)).astype(np.float32)        # background at about -62 dB
    spoken = [(1.0, 3.0, 120), (3.3, 4.5, 120), (4.6, 6.0, 120),                        # a: silences of 0.3 s and 0.1 s
              (8.0, 10.0, 210), (10.5, 12.0, 210),                                       # b: silence of 0.5 s ...
              (9.9, 10.6, 120),                                                          # ... but a talks through it
              (13.0, 16.0, 210)]                                                         # b again
    for t0, t1, f0 in spoken:
        i, x = voice(t0, t1, f0)
        wav[i:i + len(x)] += x
    burst_at = int(14.0 * SR)                                                           # b: 0.3 s silence with a click in it
    wav[burst_at:burst_at + int(0.3 * SR)] = rng.standard_normal(int(0.3 * SR)) * 10 ** (-62 / 20)
    wav[burst_at + int(0.14 * SR):burst_at + int(0.16 * SR)] += 0.05
    reference = pd.DataFrame([(name, a, 1.0, 6.2), (name, a, 9.9, 10.6),               # a's first segment ends 0.2 s late
                              (name, b, 8.0, 12.0), (name, b, 13.0, 16.0)],
                             columns=["meeting", "speaker", "start", "end"])
    return wav, reference
