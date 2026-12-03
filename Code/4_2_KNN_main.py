import pandas as pd
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
import argparse


def main(args):
    df = pd.read_csv("data/knn_dataset/knn_dataset.csv")
    X = df.drop(columns=["diagnosis"]).values
    y = df["diagnosis"].values

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

    # Initialize and fit model
    model = KNeighborsClassifier(n_neighbors=args.k, metric=args.metric, weights=args.weights)
    model.fit(X_train, y_train)

    # Evaluate
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    print(f"[RESULT] K={args.k}, Metric='{args.metric}', Weights='{args.weights}' -> Test Accuracy: {acc:.4f}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Run KNN with various metrics and weights')
    parser.add_argument('--k', type=int, default=15, help='Number of neighbors')
    parser.add_argument('--metric', type=str, default='manhattan',
                        choices=['euclidean', 'manhattan', 'cosine'],
                        help='Distance metric')
    parser.add_argument('--weights', type=str, default='distance',
                        choices=['uniform', 'distance'],
                        help='Weight type')
    args = parser.parse_args()
    main(args)
