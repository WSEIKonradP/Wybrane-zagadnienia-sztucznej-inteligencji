import numpy as np


def sigmoid(x, beta):
    return 1.0 / (1.0 + np.exp(-beta * x))


def sigmoid_diff(y, beta):
    return beta * y * (1 - y)


def tanh_diff(y, beta):
    return beta * (1 - y * y)


def mlp(x, w1, w2, beta):
    x = np.atleast_1d(np.asarray(x, dtype=float))
    w1 = np.asarray(w1, dtype=float)
    w2 = np.asarray(w2, dtype=float)
    if np.ndim(beta) == 0:
        beta_h, beta_o = float(beta), float(beta)
    else:
        beta_h, beta_o = float(beta[0]), float(beta[1])

    n_in = x.size
    n_hidden = w1.shape[0]
    if w1.shape[1] != n_in:
        raise ValueError(f"w1 must have {n_in} columns (input size), got {w1.shape[1]}")
    if w2.size != n_hidden + 1:
        raise ValueError(f"w2 must have size n_hidden+1 = {n_hidden + 1}, got {w2.size}")

    net_h = w1 @ x
    y_h = np.tanh(beta_h * net_h)

    z = np.concatenate([[1.0], y_h])
    net_o = float(w2 @ z)
    y = sigmoid(net_o, beta_o)

    return y, net_h, y_h, z, net_o
