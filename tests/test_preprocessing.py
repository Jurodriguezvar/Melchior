import numpy as np

from src.melchior.preprocessing import FEATURE_DIM, fill_gaps, normalize_sequence


def _seq(t=30):
    rng = np.random.default_rng(0)
    return rng.uniform(100, 200, size=(t, 21, 2)).astype(np.float32)


def test_normalize_shape_and_invariance():
    s = _seq()
    a = normalize_sequence(s)
    assert a.shape == (30, FEATURE_DIM)
    b = normalize_sequence(s + 50.0)  # trasladar la mano no debe cambiar nada
    assert np.allclose(a, b, atol=1e-4)
    c = normalize_sequence(s * 2.0)   # escalar tampoco
    assert np.allclose(a, c, atol=1e-3)


def test_fill_gaps():
    s = _seq()
    s[10:12] = np.nan
    assert not np.isnan(fill_gaps(s, 3)).any()
    s[10:15] = np.nan
    assert fill_gaps(s, 3) is None
