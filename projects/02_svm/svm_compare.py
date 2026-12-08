import numpy as np



def compare_rankings(scores_a, scores_b, y, k):
    """Look at each model's k highest-scoring rows. Returns (overlap, flares in A's top k, flares in B's top k)."""
    y = np.array(y)
    top_a = np.argsort(scores_a)[-k:]       # row numbers of the k highest scores
    top_b = np.argsort(scores_b)[-k:]
    overlap = len(set(top_a) & set(top_b))  # rows that appear in both lists
    return overlap, y[top_a].sum(), y[top_b].sum()
