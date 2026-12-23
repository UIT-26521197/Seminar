import numpy as np

def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))

np.random.seed(42)
N = 100
x_train = np.round(np.random.uniform(0.5, 7.5, size=N), 2)
prob_true = 1.0 / (1.0 + np.exp(-(2.0 * x_train - 8.0)))
y_train = (np.random.uniform(0, 1, size=N) < prob_true).astype(float)

M = 20
x_test = np.round(np.random.uniform(0.5, 8.0, size=M), 2)

lr = 0.1
epochs = 3000
def logistic_regression(x, y, lr, epochs):
    w = 0.0
    b = 0.0
    n = len(x)

    for _ in range(epochs):
        z = w * x + b
        probs = sigmoid(z)
        error = probs - y
        bce_loss = -np.mean(y * np.log(probs + 1e-15) + (1 - y) * np.log(1 - probs + 1e-15))

        dw = (1/n) * np.dot(error, x)
        db = (1/n) * np.sum(error)

        w -= lr * dw
        b -= lr * db

    return w, b, bce_loss
w = None
b = None
bce_loss = None
probs = None
preds = None

# ==========================================
# YOUR CODE ENDS HERE
# ==========================================

w, b, bce_loss = logistic_regression(x_train, y_train, lr, epochs)
z_test = w * x_test + b
probs = sigmoid(z_test)
preds = (probs >= 0.5).astype(float)


if w is not None and b is not None and bce_loss is not None and probs is not None and preds is not None:
    with open("output.txt", "w", encoding="utf-8") as f:
        f.write(f"{float(w):.4f} {float(b):.4f}\n")
        f.write(f"{float(bce_loss):.4f}\n")
        f.write(" ".join(f"{float(p):.4f}" for p in probs) + "\n")
        f.write(" ".join(str(int(p)) for p in preds) + "\n")
