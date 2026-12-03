import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
import os
import argparse

def plot_knn_decision_boundary(k, X_train, y_train, X_test, y_test, xx, yy, save_dir="results/knn"):
    os.makedirs(save_dir, exist_ok=True)
    model = KNeighborsClassifier(n_neighbors=k)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    Z = model.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)

    plt.figure(figsize=(6, 5))
    plt.contourf(xx, yy, Z, alpha=0.3, cmap='viridis')
    plt.scatter(X_train[:, 0], X_train[:, 1], c=y_train, cmap='viridis', edgecolor='k')
    plt.title(f"K={k} - Accuracy: {acc:.4f}")
    plt.xlabel("Feature 1")
    plt.ylabel("Feature 2")
    plt.tight_layout()

    save_path = os.path.join(save_dir, f"knn_k{k}_decision_boundary.png")
    plt.savefig(save_path)
    plt.show()
    print(f"[INFO] K={k}, Accuracy={acc:.4f}, Plot saved to {save_path}")

def main(args):

    # Load dataset
    df = pd.read_csv("data/knn_dataset/knn_2d_dataset.csv")
    X = df[["PCA1", "PCA2"]].values
    y = df["diagnosis"].values

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

    # Create mesh grid
    xx, yy = np.meshgrid(
        np.linspace(X[:, 0].min() - 1, X[:, 0].max() + 1, 300),
        np.linspace(X[:, 1].min() - 1, X[:, 1].max() + 1, 300)
    )

    plot_knn_decision_boundary(args.k, X_train, y_train, X_test, y_test, xx, yy)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='KNN Visualization with decision boundaries')
    parser.add_argument('--k', type=int, default=5, help='Number of neighbors for KNN')
    args = parser.parse_args()
    main(args)