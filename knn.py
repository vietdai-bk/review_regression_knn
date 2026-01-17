import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, accuracy_score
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

def euclid_distance(x, y):
    return np.sqrt(np.sum((x-y)**2))

def manhattan_distance(x, y):
    return np.sum(np.abs(x-y))

def knn_one_sample(x_train, y_train, x_test, k=3):
    distance = [manhattan_distance(x_test, x) for x in x_train]
    k_near = np.argsort(distance)[:k]
    labels = [y_train[i] for i in k_near]
    most_label = np.bincount(labels).argmax()
    return most_label

def knn(x_train, y_train, x_test, k=3):
    y_pred = []
    for x in x_test:
        y_pred.append(knn_one_sample(x_train, y_train, x))
    return y_pred

if __name__ == "__main__":
    data = pd.read_csv("Iris.csv")
    data["Species"], _ = pd.factorize(data["Species"]) # convert labels to numbers
    y = data["Species"].to_numpy()
    x = data.drop(columns=["Species", "Id"]).to_numpy()
    x_train, y_train, x_test, y_test = split_data(x, y, test_size=0.2)
    x_train, mean, std = normalization(x_train)
    x_test, _, _ = normalization(x_test, mean, std)
    x_test_knn = x_test[0]
    y_pred_test = knn(x_train, y_train, x_test)
    print(f"Accuracy: {accuracy_score(y_test, y_pred_test):.2f}")
    cf = confusion_matrix(y_test, y_pred_test)
    sb.heatmap(cf, annot=True, fmt="d", cmap="Blues")
    plt.show()