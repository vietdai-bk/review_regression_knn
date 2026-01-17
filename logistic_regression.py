import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
import seaborn as sb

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

def BCE(y_pred, y_true): # loss function
    m = len(y_pred)
    return -(1/m) * np.sum(y_true*np.log(y_pred+1e-6) + (1-y_true)*np.log(1-y_pred+1e-6))

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def GD(x, y_true, epochs=0, lr=0.002, epsilon=1e-6):
    m, n = x.shape
    w = np.random.rand(n) * 0.001
    b = np.random.rand() * 0.001
    cost_loss = []
    for epoch in range(epochs):
        y_pred = sigmoid(np.dot(x, w) + b)
        loss = BCE(y_pred, y_true)
        cost_loss.append(loss)
        dw = (1/m) * np.dot(x.T, y_pred - y_true)
        db = (1/m) * np.sum(y_pred - y_true)
        w = w - lr*dw
        b = b - lr*db
        if epoch>2 and np.abs(cost_loss[-2] - cost_loss[-1]) < epsilon:
            print(f"Stop at {epoch+1}")
            break
        print(f"Epoch: {epoch+1} Loss:{loss:.2f}")
    return w, b, cost_loss

def accuracy(y_pred, y_true):
    m = len(y_true)
    return (1/m) * np.sum(y_pred==y_true)
    
if __name__ == "__main__":
    data = pd.read_csv("Iris_binary.csv")
    data["Species"], _ = pd.factorize(data["Species"]) # convert labels to numbers
    y = data["Species"].to_numpy()
    x = data.drop(columns=["Species", "Id"]).to_numpy()
    x_train, y_train, x_test, y_test = split_data(x, y, test_size=0.3)
    x_train, mean, std = normalization(x_train)
    x_test, _, _ = normalization(x_test, mean, std)
    w, b, cost_loss = GD(x_train, y_train)
    y_pred_test = np.round(sigmoid(np.dot(x_test, w) + b)).astype(int)
    print("Accuracy: ",accuracy(y_pred_test, y_test))
    cf = confusion_matrix(y_test, y_pred_test)
    sb.heatmap(cf, fmt="d", cmap="Blues", annot=True, xticklabels=["Iris-setosa","Iris-versicolor"], yticklabels=["Iris-setosa","Iris-versicolor"])
    plt.show()