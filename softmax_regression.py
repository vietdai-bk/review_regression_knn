import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, accuracy_score
import seaborn as sb

NUM_CLASSES = 3

def split_data(features, labels, test_size=0.2):
    np.random.seed(42)
    idx = np.random.permutation(len(features))
    test_size = int(len(features)*test_size)
    idx_test = idx[:test_size]
    idx_train = idx[test_size:]
    x_train, x_test = features[idx_train], features[idx_test]
    y_train, y_test = labels[idx_train], labels[idx_test]
    return x_train, y_train, x_test, y_test

def normalization(x, mean=None, std=None):
    if mean is None or std is None:
        mean = np.mean(x, axis=0)
        std = np.std(x, axis=0)
    return (x - mean) / std, mean, std

def one_hot_encode(y):
    m = len(y)
    y_one_hot = np.zeros((m, NUM_CLASSES))
    y_one_hot[np.arange(m), y] = 1
    return y_one_hot

def cross_entropy(y_pred, y_true):
    return -np.sum(y_true*np.log(y_pred+1e-10))

def softmax(z): # z = [z1 z2 z3 ...] = [e^z1 e^z2 e^z3 ...] => [e^z1/sum e^z2/sum ...]
    exp_z = np.exp(z)
    return exp_z / np.sum(exp_z, axis=1, keepdims=True)

def GD(x, y_true, epochs=100000, lr=0.002):
    m, n = x.shape
    w = np.zeros((n, NUM_CLASSES)) 
    b = np.zeros(NUM_CLASSES)
    cost_loss = []
    for epoch in range(epochs):
        y_pred = softmax(np.dot(x, w)+b)
        loss = cross_entropy(y_pred, y_true)
        cost_loss.append(loss)
        dw = (1/m) * np.dot(x.T, y_pred - y_true)
        db = (1/m) * np.sum(y_pred - y_true)
        w = w - lr*dw
        b = b - lr*db
    return w, b, cost_loss

if __name__ == "__main__":
    data = pd.read_csv("Iris.csv")
    data["Species"], _ = pd.factorize(data["Species"]) # convert labels to numbers
    y = data["Species"].to_numpy()
    x = data.drop(columns=["Species", "Id"]).to_numpy()
    x_train, y_train, x_test, y_test = split_data(x, y, test_size=0.2)
    x_train, mean, std = normalization(x_train)
    x_test, _, _ = normalization(x_test, mean, std)
    y_train = one_hot_encode(y_train)
    w, b, cost_loss = GD(x_train, y_train)
    y_pred_test = np.argmax(softmax(np.dot(x_test, w) + b), axis=1)
    print(f"Accuracy: {accuracy_score(y_test, y_pred_test):.2f}")
    cf = confusion_matrix(y_test, y_pred_test)
    sb.heatmap(cf, fmt="d", cmap="Blues", annot=True)
    # plt.plot(cost_loss)
    plt.show()