import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from src.core import score, train
from src.data import make_data


def test_data_shape_and_churn_rate():
    df = make_data(n=1000, seed=1)
    assert len(df) == 1000
    assert df.isna().sum().sum() == 0
    assert 0.10 < df.churn.mean() < 0.30


def test_same_seed_gives_same_data():
    pd.testing.assert_frame_equal(make_data(seed=7), make_data(seed=7))


def test_probabilities_are_valid():
    df = make_data()
    s = score(train(df), df, 0.10, 0.2, 0.7)
    assert s.churn_prob.between(0, 1).all()


def test_saving_formula():
    df = make_data()
    s = score(train(df), df, 0.10, 0.2, 0.7)
    expected = 0.7 * s.churn_prob * 0.10 * df.premium_m - 0.2
    assert np.allclose(s.exp_saving, expected)


def test_higher_success_never_lowers_saving():
    df = make_data()
    m = train(df)
    low = score(m, df, 0.10, 0.2, 0.3).exp_saving
    high = score(m, df, 0.10, 0.2, 0.9).exp_saving
    assert (high >= low).all()


def test_competitor_offer_raises_risk():
    df = make_data()
    m = train(df)
    base = df.head(50).copy()
    a, b = base.copy(), base.copy()
    a["comp_offer"], b["comp_offer"] = 0, 1
    pa = score(m, a, 0.1, 0.2, 0.7).churn_prob
    pb = score(m, b, 0.1, 0.2, 0.7).churn_prob
    assert (pb > pa).all()