import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import argparse
from utils.utils import accuracy

from scipy import linalg
from sklearn.preprocessing import StandardScaler
from sklearn.datasets import load_iris ,load_wine
from models.MyDiscriminantAnalysis import MyDiscriminantAnalysis
import os


def main(args):

    if args.dataset == 'iris':
        data = load_iris()
        X = data.data[:, :2]
        y = data.target
        X = X[y > 0]
        y = y[y > 0]
        y -= 1
        target_names = data.target_names[1:]
        x_label, y_label = 'Sepal length', 'Sepal width'

    elif args.dataset == 'wine':
        data = load_wine()
        X = data.data
        y = data.target
        X = X[y < 2][:, :2]
        y = y[y < 2]
        target_names = data.target_names[:2]
        x_label, y_label = data.feature_names[0], data.feature_names[1]

    else:
        raise ValueError("DATASET must be 'iris' or 'wine'")

    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    # Train model
    assert args.boundary in ['linear', 'quadratic']
    model = MyDiscriminantAnalysis(mode=args.boundary)
    model.fit(X, y)
    y_pred = model.predict(X)

    acc = accuracy(y_pred, y)
    # Create mesh grid
    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 200),
                        np.linspace(y_min, y_max, 200))
    X_grid = np.c_[xx.ravel(), yy.ravel()]
    zz = model.predict_proba(X_grid)[:, 1].reshape(xx.shape)

    # Plotting utility
    def plot_ellipse(splot, mean, cov, color):
        v, w = linalg.eigh(cov)
        u = w[:, 0]
        angle = np.arctan2(u[1], u[0])
        angle = 180 * angle / np.pi
        ell = mpl.patches.Ellipse(mean, 2 * v[0]**0.5, 2 * v[1]**0.5,
                                angle=angle, facecolor=color,
                                edgecolor="black", linewidth=2)
        ell.set_clip_box(splot.bbox)
        ell.set_alpha(0.5)
        splot.add_artist(ell)
        splot.set_xticks(())
        splot.set_yticks(())

    # Plot decision boundary and ellipses
    plt.figure()
    splot = plt.subplot(1, 1, 1)
    plt.contourf(xx, yy, zz, alpha=0.5, cmap="coolwarm")
    plt.contour(xx, yy, zz, [0.5], linewidths=2., colors='k')
    plt.scatter(X[y == 0, 0], X[y == 0, 1], c='b', label=target_names[0])
    plt.scatter(X[y == 1, 0], X[y == 1, 1], c='r', label=target_names[1])

    if args.boundary == 'linear':
        plot_ellipse(splot, model.means[0], model.shared_covariance, 'b')
        plot_ellipse(splot, model.means[1], model.shared_covariance, 'r')
    else:
        plot_ellipse(splot, model.means[0], model.covariances[0], 'b')
        plot_ellipse(splot, model.means[1], model.covariances[1], 'r')
    os.makedirs('results/GDA', exist_ok=True)
    plt.legend()
    plt.title(f'{args.dataset.capitalize()} Dataset - {args.boundary.capitalize()} Discriminant Analysis (ACC: {acc:.4f})')
    print(f'ACC: {acc:.4f}')
    plt.xlabel(x_label)
    plt.ylabel(y_label)
    plt.tight_layout()
    plt.savefig(f'results/GDA/{args.dataset}_{args.boundary}_result.png')

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='GDA Visualization')
    parser.add_argument('--dataset', type=str, choices=['iris', 'wine'], default='wine',
                        help='Choose dataset: iris or wine')
    parser.add_argument('--boundary', type=str, choices=['linear', 'quadratic'], default='linear',
                        help='Choose decision boundary type: linear or quadratic')
    args = parser.parse_args()
    main(args)
