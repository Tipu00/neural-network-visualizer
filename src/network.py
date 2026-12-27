"""A neural network written from scratch: only NumPy, no ML libraries."""
import numpy as np


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)  # avoids overflow
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


class Network:
    """Fully connected layers with ReLU between them and softmax at the end."""

    def __init__(self, sizes, seed=0, dtype=np.float32):
        rng = np.random.default_rng(seed)
        self.sizes = list(sizes)
        self.params = []  # W1, b1, W2, b2, ...
        for n_in, n_out in zip(sizes, sizes[1:]):
            # He initialisation keeps signals a sensible size through ReLU.
            w = rng.normal(0, np.sqrt(2 / n_in), (n_in, n_out))
            self.params += [w.astype(dtype), np.zeros(n_out, dtype)]
        self.m = [np.zeros_like(p) for p in self.params]
        self.v = [np.zeros_like(p) for p in self.params]
        self.steps = 0

    def forward(self, x):
        """Return the activations of every layer, input first."""
        activations = [x]
        last = len(self.params) - 2
        for i in range(0, len(self.params), 2):
            z = activations[-1] @ self.params[i] + self.params[i + 1]
            activations.append(softmax(z) if i == last else np.maximum(z, 0))
        return activations

    def loss(self, x, y):
        p = self.forward(x)[-1]
        return -np.log(p[np.arange(len(y)), y] + 1e-12).mean()

    def gradients(self, x, y):
        """Backpropagation: push the error back one layer at a time."""
        activations = self.forward(x)
        delta = activations[-1].copy()  # softmax + cross-entropy gives p - y
        delta[np.arange(len(y)), y] -= 1
        delta /= len(y)

        grads = [None] * len(self.params)
        for i in range(len(self.params) - 2, -1, -2):
            before = activations[i // 2]
            grads[i] = before.T @ delta
            grads[i + 1] = delta.sum(axis=0)
            if i > 0:
                # ReLU only passes the error through neurons that fired.
                delta = (delta @ self.params[i].T) * (before > 0)
        return grads

    def step(self, grads, lr, beta1=0.9, beta2=0.999, eps=1e-8):
        """One Adam update."""
        self.steps += 1
        for p, g, m, v in zip(self.params, grads, self.m, self.v):
            m += (1 - beta1) * (g - m)
            v += (1 - beta2) * (g * g - v)
            m_hat = m / (1 - beta1 ** self.steps)
            v_hat = v / (1 - beta2 ** self.steps)
            p -= lr * m_hat / (np.sqrt(v_hat) + eps)

    def predict(self, x):
        return self.forward(x)[-1].argmax(axis=1)
