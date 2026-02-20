import random


class Perceptron:
    def __init__(self, n, bias=True):
        self.w = []
        for i in range(n):
            self.w.append(random.uniform(-0.5, 0.5))
        if bias:
            self.b = random.uniform(-0.5, 0.5)
        else:
            self.b = 0

    def predict(self, x):
        s = self.b
        for i in range(len(self.w)):
            s = s + self.w[i] * x[i]
        if s >= 0:
            return 1
        else:
            return 0

    def train(self, xx, d, eta, tol, max_epoch=5000, verbose=True):
        errors = []
        for epoch in range(max_epoch):
            for i in range(len(xx)):
                y = self.predict(xx[i])
                if y != d[i]:
                    diff = d[i] - y
                    for j in range(len(self.w)):
                        self.w[j] = self.w[j] + eta * diff * xx[i][j]
                    self.b = self.b + eta * diff
            err, _ = self.evaluate_test(xx, d)
            errors.append(err)
            if verbose:
                print(f"epoch {epoch + 1} error: {err:.4f}")
            if err <= tol:
                return errors
        return errors

    def evaluate_test(self, xx, d):
        pred = []
        for i in range(len(xx)):
            pred.append(self.predict(xx[i]))
        wrong = 0
        for i in range(len(xx)):
            if pred[i] != d[i]:
                wrong = wrong + 1
        if len(xx) == 0:
            return 0, pred
        return wrong / len(xx), pred
