import numpy as np
import pandas as pd


def compare_rankings(scores_a, scores_b, y, k):
    """Look at each model's k highest-scoring rows. Returns (overlap, flares in A's top k, flares in B's top k)."""
    y = np.array(y)
    top_a = np.argsort(scores_a)[-k:]       # row numbers of the k highest scores
    top_b = np.argsort(scores_b)[-k:]
    overlap = len(set(top_a) & set(top_b))  # rows that appear in both lists
    return overlap, y[top_a].sum(), y[top_b].sum()


def rank_correlation(scores_a, scores_b):
    """1 means both models order the rows the same way; near 0 means unrelated."""
    return pd.Series(scores_a).corr(pd.Series(scores_b), method="spearman")


def direction_similarity(w_a, w_b):
    """1 means w points the same way in both models (cosine of the angle between them)."""
    w_a = w_a.ravel()
    w_b = w_b.ravel()
    return np.dot(w_a, w_b) / (np.linalg.norm(w_a) * np.linalg.norm(w_b))