import numpy as np


class MyDiscriminantAnalysis:
    def __init__(self, mode='linear'):
        assert mode in ['linear', 'quadratic']
        self.mode = mode

    def fit(self, X, y):
        self.classes = np.unique(y)
        self.means = {}
        self.priors = {}
        self.covariances = {}
        self.shared_covariance = None
        
        for c in self.classes:
            X_c = X[y == c]
            self.means[c] = np.mean(X_c, axis=0)
            self.priors[c] = len(X_c) / len(X)
            self.covariances[c] = np.cov(X_c, rowvar=False)

        if self.mode == 'linear':
            self.shared_covariance = sum(
                self.priors[c] * self.covariances[c] for c in self.classes
            )

        return self

    def _discriminant(self, x, c):
        mean = self.means[c]
        prior = self.priors[c]
        delta = None
        if self.mode == 'linear':
            
            
           # ====================Edit here==========================            
            pass
            # =========================================================

        else:
            # ====================Edit here==========================
            pass
           # =========================================================
        return delta


    def predict(self, X):
        return np.array([
            max(self.classes, key=lambda c: self._discriminant(x, c))
            for x in X
        ])




    def predict_proba(self, X):
        scores = np.array([
            [self._discriminant(x, c) for c in self.classes]
            for x in X
        ])
        scores -= scores.max(axis=1, keepdims=True)
        probabilities = np.exp(scores)
        return probabilities / probabilities.sum(axis=1, keepdims=True)
