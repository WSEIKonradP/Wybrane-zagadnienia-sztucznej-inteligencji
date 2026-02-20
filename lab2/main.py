import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)
from perceptron import Perceptron

path_nb = ""

def load_mnist():
    train_df = pd.read_csv(path_nb + "mnist_train.csv", header=None)
    test_df = pd.read_csv(path_nb + "mnist_test.csv", header=None)
    X_train = train_df.iloc[:, 1:].values
    y_train = train_df.iloc[:, 0].values
    X_test = test_df.iloc[:, 1:].values
    y_test = test_df.iloc[:, 0].values
    return X_train, y_train, X_test, y_test


def filter_two_digits(X_train, y_train, X_test, y_test, digit_a=3, digit_b=7):
    mask_train = (y_train == digit_a) | (y_train == digit_b)
    mask_test = (y_test == digit_a) | (y_test == digit_b)
    X_train_f = X_train[mask_train]
    y_train_f = np.where(y_train[mask_train] == digit_a, 1, 0)
    X_test_f = X_test[mask_test]
    y_test_f = np.where(y_test[mask_test] == digit_a, 1, 0)
    return X_train_f, y_train_f, X_test_f, y_test_f


def show_samples(X, y, n=6, title="Samples"):
    _, axes = plt.subplots(2, 3, figsize=(6, 4))
    axes = axes.flatten()
    for i in range(min(n, len(X))):
        axes[i].imshow(X[i].reshape(28, 28), cmap="gray")
        axes[i].set_title(f"label {y[i]}")
        axes[i].axis("off")
    plt.suptitle(title)
    plt.tight_layout()
    plt.savefig(path_nb + "lab2_samples.png")
    plt.show()


def normalize(X_train, X_test):
    X_train = X_train.astype(np.float64) / 255.0
    X_test = X_test.astype(np.float64) / 255.0
    return X_train, X_test


def run_training(X_train, y_train, X_test, y_test):
    n_features = X_train.shape[1]
    p = Perceptron(n_features, bias=True)
    X_train_list = X_train.tolist()
    y_train_list = y_train.tolist()
    errors = p.train(X_train_list, y_train_list, eta=0.01, tol=0, verbose=True)
    err_test, y_pred_list = p.evaluate_test(X_test.tolist(), y_test.tolist())
    print(f"\nTest set: error = {err_test:.4f}, misclassified = {int(err_test * len(y_test))} / {len(y_test)}")
    return p, errors, y_pred_list


def print_confusion_matrix(y_test, y_pred):
    cm = confusion_matrix(y_test, y_pred)
    print("Confusion matrix:")
    print(cm)


def print_metrics(y_test, y_pred):
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, pos_label=1, zero_division=0)
    rec = recall_score(y_test, y_pred, pos_label=1, zero_division=0)
    f1 = f1_score(y_test, y_pred, pos_label=1, zero_division=0)
    print("Metrics (class 1 = positive):")
    print(f"  accuracy:  {acc:.4f}")
    print(f"  precision: {prec:.4f}")
    print(f"  recall:    {rec:.4f}")
    print(f"  F1-score:  {f1:.4f}")


def predict_custom_image(p, image_path):
    try:
        from PIL import Image
        img = Image.open(image_path).convert("L")
        img = img.resize((28, 28))
        arr = np.array(img)
        vec = (255 - arr).flatten() / 255.0
        pred = p.predict(vec.tolist())
        print(f"\nCustom image {image_path} -> predicted class: {pred}")
        return pred
    except FileNotFoundError:
        print(f"\nFile {image_path} not found. Draw a digit, save as 28x28 or resize with PIL.")
        return None
    except Exception as e:
        print(f"\nError loading image: {e}")
        return None


if __name__ == "__main__":
    np.random.seed(42)

    X_train, y_train, X_test, y_test = load_mnist()
    X_train, y_train, X_test, y_test = filter_two_digits(
        X_train, y_train, X_test, y_test, digit_a=3, digit_b=7
    )
    show_samples(X_train, y_train, n=6, title="Training samples (3=1, 7=0)")
    X_train, X_test = normalize(X_train, X_test)
    p, errors, y_pred_list = run_training(X_train, y_train, X_test, y_test)

    plt.figure()
    plt.plot(range(1, len(errors) + 1), errors)
    plt.xlabel("epoch")
    plt.ylabel("training error")
    plt.title("Error per epoch")
    plt.grid(True)
    plt.savefig(path_nb + "lab2_learning_curve.png")
    plt.show()

    y_pred = np.array(y_pred_list)

    print_confusion_matrix(y_test, y_pred)
    print_metrics(y_test, y_pred)
    predict_custom_image(p, path_nb + "my_digit.png")
