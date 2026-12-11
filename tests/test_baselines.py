import numpy as np
import pandas as pd
import pytest

from whoseturn import baselines as B


def cands():
    rows = []
    for e in range(60):
        nxt = e % 3
        for c in range(3):
            rows.append({"event_id": f"e{e:02d}", "candidate": f"s{c}", "is_next": int(c == nxt), "group": f"g{e % 6}",
                         "floor_rank": 1 if c == nxt else 2 + (c > nxt), "voice_rank": 1, "never_spoke": 0,
                         "since_voice_s": 5.0, "since_floor_s": 3.0 if c == nxt else 30.0, "share_60": 0.3,
                         "share_300": 0.3, "share_all": 0.3, "speech_10_s": 0.0, "speech_in_turn_s": 0.0})
    return pd.DataFrame(rows)


def test_rule_credit_handles_ties_in_expectation():
    c = cands()
    assert B.rule_credit(c, -c.floor_rank).mean() == 1.0                    # always the previous floor holder
    assert B.rule_credit(c, -c.voice_rank).mean() == pytest.approx(1 / 3)   # three-way tie: credit 1/3
    assert B.rule_credit(c, pd.Series(-np.inf, index=c.index)).mean() == pytest.approx(1 / 3)


def test_ranker_learns_and_respects_groups():
    c = B.add_ranker_features(cands())
    credit = B.ranker_cv_credit(c, B.RANKER_FEATURES, c.group, n_splits=3)
    assert credit.mean() > 0.95 and len(credit) == 60


def test_group_bootstrap():
    values = pd.Series([1.0] * 50 + [0.0] * 50)
    groups = pd.Series(["a"] * 50 + ["b"] * 50)
    mean, lo, hi = B.group_bootstrap_ci(values, groups, n_boot=500)
    assert mean == 0.5 and lo == 0.0 and hi == 1.0             # two groups that disagree: a wide, honest interval
    d, dlo, dhi = B.paired_group_bootstrap(values, values, groups, n_boot=200)
    assert (d, dlo, dhi) == (0.0, 0.0, 0.0)
