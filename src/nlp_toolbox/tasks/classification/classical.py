"""Sparse bag-of-words baselines and a one-vs-rest NB-SVM."""

import joblib
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import BernoulliNB, MultinomialNB
from sklearn.neighbors import KNeighborsClassifier, NearestCentroid
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

from .data import tokenize


def _tokens(text):
    return tokenize(text) or ["<empty>"]


class NBSVM(ClassifierMixin, BaseEstimator):
    def __init__(self, alpha=1.0, c=1.0, seed=42):
        self.alpha = alpha
        self.c = c
        self.seed = seed

    def fit(self, features, labels):
        labels = np.asarray(labels)
        self.classes_ = np.unique(labels)
        self.classifiers_ = []
        # Use a separate smoothed log-count ratio for each one-vs-rest classifier.
        for label in self.classes_:
            positive = labels == label
            p = np.asarray(features[positive].sum(axis=0)).ravel() + self.alpha
            q = np.asarray(features[~positive].sum(axis=0)).ravel() + self.alpha
            ratio = np.log((p / p.sum()) / (q / q.sum()))
            classifier = LinearSVC(C=self.c, random_state=self.seed)
            classifier.fit(features.multiply(ratio), positive)
            self.classifiers_.append((ratio, classifier))
        return self

    def predict(self, features):
        scores = np.column_stack([
            classifier.decision_function(features.multiply(ratio))
            for ratio, classifier in self.classifiers_
        ])
        return self.classes_[scores.argmax(axis=1)]


def train(model, texts, labels, options, seed):
    vectorizer_options = {
        "tokenizer": _tokens,
        "token_pattern": None,
        "lowercase": False,
        "ngram_range": (1, options.get("word_ngrams", 2)),
        "min_df": options.get("min_df", 1),
    }
    c = options.get("c", 1.0)
    alpha = options.get("alpha", 1.0)
    if model == "nb-svm":
        pipeline = make_pipeline(
            CountVectorizer(binary=True, **vectorizer_options),
            NBSVM(alpha=alpha, c=c, seed=seed),
        )
    elif model == "bernoulli-nb":
        pipeline = make_pipeline(CountVectorizer(binary=True, **vectorizer_options), BernoulliNB(alpha=alpha))
    elif model == "naive-bayes":
        pipeline = make_pipeline(CountVectorizer(**vectorizer_options), MultinomialNB(alpha=alpha))
    else:
        estimators = {
            "logistic-regression": LogisticRegression(C=c, max_iter=500, random_state=seed),
            "linear-svm": LinearSVC(C=c, random_state=seed),
            "knn": KNeighborsClassifier(
                n_neighbors=min(options.get("neighbors", 3), len(texts)),
                metric="cosine",
                algorithm="brute",
            ),
            "nearest-centroid": NearestCentroid(metric="euclidean"),
        }
        pipeline = make_pipeline(TfidfVectorizer(**vectorizer_options), estimators[model])
    return pipeline.fit(texts, labels)


def save(model, path):
    joblib.dump(model, path)


def load(path):
    return joblib.load(path)
