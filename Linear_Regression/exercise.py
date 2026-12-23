import numpy as np

np.random.seed(42)
N = 100
x_train = np.round(np.random.uniform(1.0, 10.0, size=N), 2)
noise = np.random.normal(0, 1.0, size=N)
y_train = np.round(3.5 * x_train + 8.0 + noise, 2)

M = 20
x_test = np.round(np.random.uniform(1.0, 12.0, size=M), 2)

lr = 0.01
epochs = 5000


# ==========================================
# YOUR CODE GOES HERE
# ==========================================
def linear_regression(x, y, lr, epochs):
    w = 0.0
    b = 0.0
    n = len(x)

    for _ in range(epochs):
        
            y_pred = w*x + b
            error = y_pred - y
            mse_loss = np.mean(error ** 2)

            dw = (2/n) * np.dot(error, x)
            db = (2/n) * np.sum(error)

            w -= lr * dw
            b -= lr * db
        

    return b, w, mse_loss


b = None
w = None
mse_loss = None
y_pred = None

# ==========================================
# YOUR CODE ENDS HERE
# ==========================================

b, w, mse_loss = linear_regression(x_train, y_train, lr, epochs)
y_pred = [w * x + b for x in x_test]


if b is not None and w is not None and mse_loss is not None and y_pred is not None:
    with open("output.txt", "w", encoding="utf-8") as f:
        f.write(f"{float(b):.4f} {float(w):.4f}\n")
        f.write(f"{float(mse_loss):.4f}\n")
        f.write(" ".join(f"{float(v):.4f}" for v in y_pred) + "\n")
