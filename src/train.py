"""Train the network and export it for the web page.

Run from the project folder:  python -m src.train
"""
import base64
import json

import numpy as np

from src.data import ROOT, augment, load
from src.network import Network

SIZES = [784, 64, 32, 10]
EPOCHS, BATCH, LEARNING_RATE = 40, 64, 0.002


def main():
    x, y = load("train")
    rng = np.random.default_rng(0)
    order = rng.permutation(len(x))
    held, train = order[:5000], order[5000:]
    x_val, y_val, x, y = x[held], y[held], x[train], y[train]

    net = Network(SIZES)
    history = []
    for epoch in range(EPOCHS):
        lr = LEARNING_RATE * 0.5 * (1 + np.cos(np.pi * epoch / EPOCHS))
        bent = augment(x, rng)
        for batch in np.array_split(rng.permutation(len(x)), len(x) // BATCH):
            net.step(net.gradients(bent[batch], y[batch]), lr)
        accuracy = float((net.predict(x_val) == y_val).mean())
        history.append(accuracy)
        print(f"epoch {epoch + 1:2d}  validation accuracy {accuracy:.4f}")

    # The test digits are only used here, once training is finished.
    x_test, y_test = load("t10k")
    guess = net.predict(x_test)
    confusion = np.zeros((10, 10), int)
    np.add.at(confusion, (y_test, guess), 1)
    results = {
        "test_accuracy": float((guess == y_test).mean()),
        "test_mistakes": int((guess != y_test).sum()),
        "parameters": int(sum(p.size for p in net.params)),
        "accuracy_per_digit": (confusion.diagonal() / confusion.sum(1)).round(4).tolist(),
        "validation_accuracy": history,
    }
    (ROOT / "results.json").write_text(json.dumps(results, indent=2))
    print({k: v for k, v in results.items() if k != "validation_accuracy"})

    flat = np.concatenate([p.ravel() for p in net.params]).astype("<f4")
    packed = {"sizes": SIZES, "data": base64.b64encode(flat.tobytes()).decode()}
    (ROOT / "docs" / "weights.js").write_text(
        f"globalThis.WEIGHTS = {json.dumps(packed)};\n")

    # Ten test digits with Python's answers, to check the JavaScript matches.
    first = [int(np.flatnonzero(y_test == d)[0]) for d in range(10)]
    (ROOT / "tests" / "expected.json").write_text(json.dumps({
        "images": (x_test[first] * 255).round().astype(int).tolist(),
        "probabilities": net.forward(x_test[first])[-1].tolist(),
    }))


if __name__ == "__main__":
    main()
