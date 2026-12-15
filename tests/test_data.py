import numpy as np

from lazygrad import make_toy_digit_dataset

def test_shapes_dtypes_and_label_range():
    X, y = make_toy_digit_dataset(50, seed=0)
    assert X.shape == (50, 9) and X.dtype == np.float32
    assert y.shape == (50,) and y.dtype == np.int64
    assert set(y.tolist()) <= {0, 1, 2}

def test_seed_reproducible_and_different_seeds_differ():
    a, _ = make_toy_digit_dataset(20, seed=3)
    b, _ = make_toy_digit_dataset(20, seed=3)
    c, _ = make_toy_digit_dataset(20, seed=4)
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)

def test_classes_are_distinguishable():
    X, y = make_toy_digit_dataset(300, seed=0)
    means = np.stack([X[y == c].mean(axis=0) for c in range(3)])
    for i in range(3):
        for j in range(i + 1, 3):
            assert np.abs(means[i] - means[j]).max() > 0.5
