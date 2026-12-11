"""Baselines that use no audio: what conversational bookkeeping alone can predict.

Any audio model has to beat these before prosody or codec tokens can be said to
add information. Everything is evaluated on speaker-disjoint groups of meetings.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

RANKER_FEATURES = [
    "floor_rank_1", "floor_rank_2", "voice_rank_1", "voice_rank_2", "never_spoke",
    "log_since_voice", "log_since_floor", "share_60", "share_300", "share_all",
    "log_speech_10", "log_speech_in_turn",
]


def add_ranker_features(cands: pd.DataFrame) -> pd.DataFrame:
    c = cands.copy()
    for r in (1, 2):
        c[f"floor_rank_{r}"] = (c.floor_rank == r).astype(int)
        c[f"voice_rank_{r}"] = (c.voice_rank == r).astype(int)
    c["log_since_voice"] = np.log1p(c.since_voice_s)
    c["log_since_floor"] = np.log1p(c.since_floor_s)
    c["log_speech_10"] = np.log1p(c.speech_10_s)
    c["log_speech_in_turn"] = np.log1p(c.speech_in_turn_s)
    return c


def rule_credit(cands: pd.DataFrame, score: pd.Series) -> pd.Series:
    """Per-event credit of the rule "pick the candidate with the highest score".

    Ties are broken at random in expectation: if the true next speaker is among m
    tied best candidates the credit is 1/m. Returns a Series indexed by event_id.
    """
    d = pd.DataFrame({"event_id": cands.event_id.to_numpy(), "is_next": cands.is_next.to_numpy(),
                      "score": np.asarray(score, dtype=float)})
    best = d.groupby("event_id").score.transform("max")
    d["tied"] = np.isclose(d.score, best) | (np.isneginf(d.score) & np.isneginf(best))
    g = d[d.tied].groupby("event_id")
    return (g.is_next.sum() / g.is_next.size()).reindex(d.event_id.unique(), fill_value=0.0)


def ranker_cv_credit(cands: pd.DataFrame, features: list[str], groups: pd.Series, n_splits: int = 5,
                     C: float = 1.0) -> pd.Series:
    """Out-of-fold top-1 credit of a logistic ranker (one score per candidate, argmax per event).

    ``groups``: speaker-disjoint group of each candidate row; test folds never share
    a speaker with the training folds.
    """
    X = cands[features].to_numpy(float)
    y = cands.is_next.to_numpy(int)
    g = np.asarray(groups)
    score = np.full(len(cands), np.nan)
    for tr, te in GroupKFold(n_splits=min(n_splits, len(np.unique(g)))).split(X, y, g):
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000))
        score[te] = clf.fit(X[tr], y[tr]).decision_function(X[te])
    return rule_credit(cands, pd.Series(score))


def group_bootstrap_ci(values: pd.Series, groups: pd.Series, n_boot: int = 2000, seed: int = 0,
                       level: float = 0.95) -> tuple[float, float, float]:
    """Mean of ``values`` with a percentile bootstrap interval that resamples whole groups.

    Events from the same people are not independent, so the unit of resampling is the
    speaker-disjoint group, not the event.
    """
    d = pd.DataFrame({"v": np.asarray(values, dtype=float), "g": np.asarray(groups)})
    per = d.groupby("g").v.agg(["sum", "count"])
    sums, counts = per["sum"].to_numpy(), per["count"].to_numpy()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(per), size=(n_boot, len(per)))
    boots = sums[idx].sum(axis=1) / counts[idx].sum(axis=1)
    lo, hi = np.quantile(boots, [(1 - level) / 2, 1 - (1 - level) / 2])
    return float(d.v.mean()), float(lo), float(hi)


def paired_group_bootstrap(a: pd.Series, b: pd.Series, groups: pd.Series, n_boot: int = 2000, seed: int = 0,
                           level: float = 0.95) -> tuple[float, float, float]:
    """Difference of means a - b over the same events, with a group-bootstrap interval."""
    return group_bootstrap_ci(pd.Series(np.asarray(a, dtype=float) - np.asarray(b, dtype=float)), groups,
                              n_boot=n_boot, seed=seed, level=level)
