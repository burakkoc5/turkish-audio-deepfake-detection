"""Logistic regression with L2 regularisation behind a StandardScaler. Stored like the SVM pipelines."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def make_lr(settings, seed):
    return Pipeline([("scaler", StandardScaler()), ("lr", LogisticRegression(**settings, random_state=seed))])


def converged(pipeline):
    return int(pipeline["lr"].n_iter_[0]) < pipeline["lr"].max_iter


def largest_gradient(pipeline, x, labels):
    """Largest entry of the gradient of 0.5 |w|^2 + sum of log losses (C = 1), per training clip. Zero at the optimum."""
    z, lr = pipeline["scaler"].transform(x), pipeline["lr"]
    error = 1 / (1 + np.exp(-(z @ lr.coef_[0] + lr.intercept_[0]))) - labels
    return float(max(np.abs(z.T @ error + lr.coef_[0]).max(), abs(error.sum())) / len(labels))
