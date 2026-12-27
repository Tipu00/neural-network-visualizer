# Watch a neural network read your handwriting

Draw a digit and see a neural network light up, neuron by neuron, as it works out what you wrote.

![Digits being drawn while a 3D neural network lights up and picks the right answer](demo.gif)

I wrote the network **from scratch in NumPy**: the forward pass, backpropagation and the Adam optimizer, with no TensorFlow or PyTorch. The web page runs it in plain JavaScript, with no libraries and no server.

## Results

| | |
|---|---|
| Accuracy on 10,000 unseen test digits | **98.62%** (138 mistakes) |
| Best digit | 1, at 99.5% |
| Hardest digit | 8, at 97.3% |
| Size | 52,650 parameters (784 → 64 → 32 → 10) |

## What you are looking at

- **Pixels:** your drawing, resized to 28 × 28 like the training digits.
- **Neurons:** the brighter one glows, the more strongly it is firing compared with its layer.
- **Lines:** only the strongest connections are drawn. Gold pushes the next neuron up, white holds it back.
- **Answers:** each digit grows with the network's confidence.

Point at or tap a neuron in the second layer to see the ink pattern it responds to.

## Try it

Open `docs/index.html` in a browser. There is nothing to install.

To train the network yourself (it took about a minute on two CPU cores):

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m src.train
```

To run the tests:

```bash
pytest
node --test tests/network.test.js
```

## How I know it works

- **Backpropagation is checked against numerical gradients.** The test nudges individual weights and confirms the loss changes by the amount backpropagation predicts.
- **JavaScript is checked against Python.** Both must give the same probabilities for ten test digits.
- **The test digits stay unseen.** I tracked progress on 5,000 digits held back from training, and used the 10,000 test digits once at the end.

## Making it work on real drawings

A mouse drawing looks different from the training data, so two steps close the gap:

1. **Bent training digits.** Each pass trains on slightly rotated, resized, slanted and shifted copies.
2. **Matching the format.** The page rescales your strokes to the same size, thickness and centre of mass as the training digits, so small or off-centre drawings still work.

## Limits

- It only knows single digits. Draw a cat and it will still name a number, often confidently.
- 98.62% is for MNIST test digits. I haven't measured accuracy on drawings made on the page.
- A convolutional network would score higher. I chose a simple one because every neuron can be shown.

## Files

| File | What it does |
|---|---|
| `src/network.py` | The network: forward pass, backpropagation, Adam |
| `src/data.py` | Loads the digits and makes the bent copies |
| `src/train.py` | Trains, tests and exports the weights |
| `docs/` | The web page |

## Data

[MNIST](http://yann.lecun.com/exdb/mnist/) handwritten digits, by Yann LeCun, Corinna Cortes and Christopher J.C. Burges.
