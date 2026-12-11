"""Sparse EM for probabilistic latent semantic analysis on nonzero counts."""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


class PLSA(TransformerMixin, BaseEstimator):
    def __init__(self, n_components=4, epochs=20, seed=42):
        self.n_components = n_components
        self.epochs = epochs
        self.seed = seed

    @staticmethod
    def normalize(rows):
        totals = rows.sum(axis=1, keepdims=True)
        return np.divide(rows, totals, out=np.full_like(rows, 1 / rows.shape[1]), where=totals > 0)

    def expectation(self, counts, update_words):
        matrix = counts.tocoo()
        topics = self.n_components
        rng = np.random.default_rng(self.seed)
        theta = self.normalize(rng.random((matrix.shape[0], topics)) + 0.1)
        for _ in range(self.epochs):
            doc_mass = np.zeros_like(theta)
            if update_words:
                word_mass = np.full_like(self.topic_word_, 1e-10)
            for start in range(0, matrix.nnz, 4096):
                sl = slice(start, start + 4096)
                docs, words = matrix.row[sl], matrix.col[sl]
                posterior = self.normalize(theta[docs] * self.topic_word_[:, words].T)
                mass = matrix.data[sl, None] * posterior
                np.add.at(doc_mass, docs, mass)
                if update_words:
                    np.add.at(word_mass.T, words, mass)
            theta = self.normalize(doc_mass)
            if update_words:
                self.topic_word_ = self.normalize(word_mass)
        return theta

    def fit(self, X, y=None):
        rng = np.random.default_rng(self.seed)
        self.topic_word_ = self.normalize(rng.random((self.n_components, X.shape[1])) + 0.1)
        self.expectation(X, update_words=True)
        return self

    def transform(self, X):
        return self.expectation(X, update_words=False)
