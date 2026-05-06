# Softmax MNIST Classifier (from scratch)

Three short modules covering the maths and the implementation behind a
softmax classifier — all written without any deep-learning framework.

## Modules

### `backprop_walkthrough/`

LaTeX writeup carrying out the forward + backward pass by hand on a small
3-layer network (ReLU/ReLU/softmax) for one input example. Computes every
$\mathbf{s}^{(\ell)}, \mathbf{a}^{(\ell)}, \dot{\mathbf{a}}^{(\ell)}$,
the per-layer error vectors $\boldsymbol{\delta}^{(\ell)}$, and the
weight/bias updates after one gradient step at $\eta = 0.5$. Useful as a
sanity reference when implementing or debugging a backprop loop.

### `softmax_crossentropy_gradient/`

Two derivations — long-form and a 4-line shortcut — proving that the error
vector at a softmax output paired with cross-entropy loss collapses to the
clean expression

$$\boldsymbol{\delta} = \mathbf{a} - \mathbf{y}.$$

This is the identity that makes practical implementations skip the full
softmax Jacobian.

### `mnist_softmax_classifier/`

NumPy implementation of a 10-class softmax classifier for MNIST, trained
three different ways:

- Full-batch gradient descent
- Stochastic gradient descent with batch size 1
- Mini-batch SGD with batch size 100

Each variant ships its own learning-curve PDF
(`gd_learning_curves.pdf`, `sgd1_learning_curves.pdf`,
`sgd100_learning_curves.pdf`) and the trained weights are persisted in
`weights.h5` (`W: 10×784`, `b: 10×1`). The notebook also includes the
gradient derivation and a side-by-side complexity comparison.

## Running

```bash
pip install -r mnist_softmax_classifier/requirements.txt
jupyter notebook mnist_softmax_classifier/mnist_softmax.ipynb
```

Compile the LaTeX writeups with any `pdflatex`:

```bash
pdflatex backprop_walkthrough/backprop_walkthrough.tex
pdflatex softmax_crossentropy_gradient/softmax_crossentropy_gradient.tex
```
