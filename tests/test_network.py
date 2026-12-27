import numpy as np

from src.network import Network


def test_backpropagation_matches_numerical_gradients():
    """Nudge weights by hand and check the loss moves as backprop says."""
    rng = np.random.default_rng(1)
    net = Network([12, 8, 6, 4], dtype=np.float64)
    x, y = rng.random((5, 12)), rng.integers(0, 4, 5)
    grads, h = net.gradients(x, y), 1e-6
    for p, g in zip(net.params, grads):
        for _ in range(10):
            i = tuple(rng.integers(0, n) for n in p.shape)
            old = p[i]
            p[i] = old + h
            up = net.loss(x, y)
            p[i] = old - h
            down = net.loss(x, y)
            p[i] = old
            assert abs((up - down) / (2 * h) - g[i]) < 1e-6


def test_probabilities_add_up_to_one():
    out = Network([12, 8, 4]).forward(np.random.rand(7, 12))[-1]
    assert np.allclose(out.sum(axis=1), 1)


def test_it_can_learn_a_tiny_dataset():
    rng = np.random.default_rng(0)
    x, y = rng.random((20, 12)), np.arange(20) % 4
    net = Network([12, 32, 4])
    for _ in range(500):
        net.step(net.gradients(x, y), 0.01)
    assert (net.predict(x) == y).all()
