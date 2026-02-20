import numpy as np
import pandas as pd
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.pyplot as plt

path_nb = ""


def load_2d():
    df = pd.read_csv(
        path_nb + "2D.csv",
        skiprows=1,
        delimiter=";",
        names=["X1", "X2", "L"],
        decimal=",",
    )
    xx = df[["X1", "X2"]].values.tolist()
    d = df["L"].values.tolist()
    return xx, d


def load_3d():
    df = pd.read_csv(
        path_nb + "3D.csv",
        skiprows=1,
        delimiter=";",
        names=["X1", "X2", "X3", "L"],
        decimal=",",
    )
    xx = df[["X1", "X2", "X3"]].values.tolist()
    d = df["L"].values.tolist()
    return xx, d


def split_80(xx, d):
    n = len(xx)
    idx = np.random.permutation(n)
    k = int(0.8 * n)
    train_idx, test_idx = idx[:k], idx[k:]
    x_train = [xx[i] for i in train_idx]
    d_train = [d[i] for i in train_idx]
    x_test = [xx[i] for i in test_idx]
    d_test = [d[i] for i in test_idx]
    return x_train, d_train, x_test, d_test


def plot_2d(p, x_test, d_test):
    w1, w2, b = p.w[0], p.w[1], p.b
    if abs(w2) < 1e-9:
        w2 = 0.001
    x1_line = np.array([-1.2, 1.2])
    x2_line = -(w1 * x1_line + b) / w2

    plt.figure()
    mask0 = np.array(d_test) == 0
    mask1 = np.array(d_test) == 1
    x_test = np.array(x_test)
    plt.scatter(x_test[mask0, 0], x_test[mask0, 1], c="blue", alpha=0.7)
    plt.scatter(x_test[mask1, 0], x_test[mask1, 1], c="red", alpha=0.7)
    plt.plot(x1_line, x2_line, "k-", linewidth=2)
    plt.xlabel("X1")
    plt.ylabel("X2")
    plt.grid(True)
    plt.savefig("lab1_wynik_2D.png")
    plt.show()


def plot_3d(p, x_test, d_test):
    w1, w2, w3, b = p.w[0], p.w[1], p.w[2], p.b
    if abs(w3) < 1e-9:
        w3 = 0.001
    r = np.arange(-1.2, 1.21, 0.2)
    grid_x, grid_y = np.meshgrid(r, r)
    grid_z = -(w1 * grid_x + w2 * grid_y + b) / w3

    fig = plt.figure()
    ax = fig.add_subplot(111, projection="3d")
    x_test = np.array(x_test)
    d_test = np.array(d_test)
    mask0 = d_test == 0
    mask1 = d_test == 1
    ax.scatter(
        x_test[mask0, 0], x_test[mask0, 1], x_test[mask0, 2], c="blue", alpha=0.7
    )
    ax.scatter(
        x_test[mask1, 0], x_test[mask1, 1], x_test[mask1, 2], c="red", alpha=0.7
    )
    ax.plot_surface(grid_x, grid_y, grid_z, alpha=0.3, color="gray")
    ax.set_xlabel("X1")
    ax.set_ylabel("X2")
    ax.set_zlabel("X3")
    plt.savefig("lab1_wynik_3D.png")
    plt.show()


if __name__ == "__main__":
    from perceptron import Perceptron

    np.random.seed(42)

    xx2, d2 = load_2d()
    x_train2, d_train2, x_test2, d_test2 = split_80(xx2, d2)
    p2 = Perceptron(2, bias=True)
    p2.train(x_train2, d_train2, 0.01, 0)
    err_train2, _ = p2.evaluate_test(x_train2, d_train2)
    err_test2, _ = p2.evaluate_test(x_test2, d_test2)
    print("2D train err:", err_train2, "test err:", err_test2)
    plot_2d(p2, x_test2, d_test2)

    xx3, d3 = load_3d()
    x_train3, d_train3, x_test3, d_test3 = split_80(xx3, d3)
    p3 = Perceptron(3, bias=True)
    p3.train(x_train3, d_train3, 0.01, 0)
    err_train3, _ = p3.evaluate_test(x_train3, d_train3)
    err_test3, _ = p3.evaluate_test(x_test3, d_test3)
    print("3D train err:", err_train3, "test err:", err_test3)
    plot_3d(p3, x_test3, d_test3)
