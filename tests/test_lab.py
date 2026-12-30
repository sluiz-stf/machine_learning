import numpy as np
import pytest

from market_lab.dataset import prepare, simulate
from market_lab.experiment import evaluate, folds, summary
from market_lab.sequence import sequences


def test_deterministic():
    assert simulate().equals(simulate())
    assert not simulate().equals(simulate("continuous", 43))


@pytest.mark.parametrize(
    "fault", ["duplicate", "order", "volume", "nan", "range", "short"]
)
def test_invalid(fault):
    df = simulate()
    if fault == "duplicate":
        df.index = [df.index[1]] + list(df.index[1:])
    if fault == "order":
        df = df.iloc[::-1]
    if fault == "volume":
        df.iloc[9, 4] = -2
    if fault == "nan":
        df.iloc[8, 2] = np.nan
    if fault == "range":
        df.iloc[3, 1] = 0
    if fault == "short":
        df = df.iloc[:300]
    with pytest.raises(ValueError):
        prepare(df)


def test_targets():
    df = simulate()
    x, y = prepare(df)
    assert x.index[-1] == df.index[-2]
    np.testing.assert_array_equal(y.next_high, df.high.iloc[200:])
    np.testing.assert_array_equal(y.up, (df.close.diff().iloc[200:] > 0).astype(int))


def test_future_does_not_change_features():
    bars = simulate()
    x, _ = prepare(bars)
    bars.iloc[700:, :4] *= 2
    changed, _ = prepare(bars)
    assert x.loc[: bars.index[699]].equals(changed.loc[: bars.index[699]])


def test_gap_and_test_coverage():
    x, y = prepare(simulate())
    seen = set()
    for a, b in folds(len(x)):
        assert y.target_time.iloc[a[-1]] < x.index[b[0]]
        assert not seen.intersection(b)
        seen.update(b)
    assert len(seen) == 400


def test_lstm_scaler_and_windows():
    x, _ = prepare(simulate())
    train, test = next(folds(len(x)))
    arr = x.to_numpy()
    a, b, scaler = sequences(arr, train, test)
    assert len(a) == len(train) - 11 and len(b) == len(test)
    np.testing.assert_allclose(scaler.mean_, arr[train].mean(axis=0))
    np.testing.assert_allclose(
        b[0], scaler.transform(arr[test[0] - 11 : test[0] + 1]), rtol=1e-5
    )
    arr[test] += 1000
    np.testing.assert_array_equal(a, sequences(arr, train, test)[0])


def test_evaluation():
    rows = evaluate(simulate(), deep=False)
    assert rows.index.is_unique and len(rows) == 400
    stats = summary(rows)
    for name, values in stats["classification"].items():
        assert np.sum(values["matrix"]) == 400
        assert values["accuracy"] == pytest.approx((rows[name] == rows.up).mean())
    assert stats["regression"]["Persistence"]["mae"] == pytest.approx(
        abs(rows.next_high - rows.high).mean()
    )
    for _, g in rows.groupby("fold"):
        assert g.Majority.nunique() == 1


def test_neural():
    pytest.importorskip("torch")
    rows = evaluate(simulate("continuous", 43, 400))
    assert np.isfinite(rows.LSTM).all()
    assert "LSTM" in summary(rows)["regression"]
