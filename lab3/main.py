import numpy as np
import matplotlib.pyplot as plt
from mlp import mlp, sigmoid_diff, tanh_diff

xx = np.array([[1, -1, -1], [1, -1, 1], [1, 1, -1], [1, 1, 1]], dtype=float)
d = np.array([0.0, 1.0, 1.0, 0.0])


def classify(y):
    if y > 0.9:
        return 1
    if y < 0.1:
        return 0
    return None


def classification_error(xx, d, w1, w2, beta):
    wrong = 0
    for i in range(len(d)):
        y, _, _, _, _ = mlp(xx[i], w1, w2, beta)
        c = classify(y)
        if c is None or c != int(d[i]):
            wrong += 1
    return wrong / len(d)


def train_sample(xx, d, w1, w2, eta, beta):
    errors = []
    for i in range(len(d)):
        x = xx[i]
        target = d[i]
        y, _, y_h, z, _ = mlp(x, w1, w2, beta)
        if np.ndim(beta) == 0:
            beta_h, beta_o = beta, beta
        else:
            beta_h, beta_o = beta[0], beta[1]
        delta_o = (y - target) * sigmoid_diff(y, beta_o)
        grad_w2 = delta_o * z
        delta_h = (delta_o * w2[1:]) * tanh_diff(y_h, beta_h)
        grad_w1 = np.outer(delta_h, x)
        w1 = w1 - eta * grad_w1
        w2 = w2 - eta * grad_w2
    err = classification_error(xx, d, w1, w2, beta)
    errors.append(err)
    return w1, w2, errors


def train_epoch(xx, d, w1, w2, eta, beta):
    grad_w1_acc = np.zeros_like(w1)
    grad_w2_acc = np.zeros_like(w2)
    for i in range(len(d)):
        x = xx[i]
        target = d[i]
        y, _, y_h, z, _ = mlp(x, w1, w2, beta)
        if np.ndim(beta) == 0:
            beta_h, beta_o = beta, beta
        else:
            beta_h, beta_o = beta[0], beta[1]
        delta_o = (y - target) * sigmoid_diff(y, beta_o)
        grad_w2_acc += delta_o * z
        delta_h = (delta_o * w2[1:]) * tanh_diff(y_h, beta_h)
        grad_w1_acc += np.outer(delta_h, x)
    w1 = w1 - eta * grad_w1_acc
    w2 = w2 - eta * grad_w2_acc
    err = classification_error(xx, d, w1, w2, beta)
    return w1, w2, [err]


def run_until_convergence(xx, d, w1_init, w2_init, eta, beta, train_fn, max_epochs=100000):
    w1, w2 = np.copy(w1_init), np.copy(w2_init)
    all_errors = []
    for epoch in range(max_epochs):
        w1, w2, err_list = train_fn(xx, d, w1, w2, eta, beta)
        all_errors.append(err_list[0])
        if err_list[0] == 0:
            print(f"Converged at epoch {epoch + 1}")
            break
    return np.array(all_errors)


def init_weights(n_in=3, n_hidden=2, seed=42):
    np.random.seed(seed)
    w1 = np.random.uniform(-0.5, 0.5, (n_hidden, n_in))
    w2 = np.random.uniform(-0.5, 0.5, n_hidden + 1)
    return w1, w2


if __name__ == "__main__":
    eta = 0.5
    beta = 1.0
    n_hidden = 2
    n_in = xx.shape[1]

    w1_s, w2_s = init_weights(n_in, n_hidden, seed=42)
    w1_e, w2_e = init_weights(n_in, n_hidden, seed=42)

    print("Training: update after each sample (online)...")
    errors_sample = run_until_convergence(xx, d, w1_s, w2_s, eta, beta, train_sample)
    print("Training: update after each epoch (batch)...")
    errors_epoch = run_until_convergence(xx, d, w1_e, w2_e, eta, beta, train_epoch)

    plt.figure(figsize=(8, 4))
    plt.plot(range(1, len(errors_sample) + 1), errors_sample, label="update per sample")
    plt.plot(range(1, len(errors_epoch) + 1), errors_epoch, label="update per epoch")
    plt.xlabel("epoch")
    plt.ylabel("classification error")
    plt.title("XOR: error vs epoch")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("lab3_error_vs_epoch.png")
    plt.show()
