import numpy as np
import matplotlib.pyplot as plt


def plot_scores(scores, y, best_t, title):
    """Histogram of scores for flares vs non-flares, with the cutoffs marked."""
    y = np.array(y)
    low, high = np.percentile(scores, [0.5, 99.5])    # zoom in on where most scores are
    bins = np.linspace(low, high, 80)

    plt.hist(scores[y == 0], bins=bins, alpha=0.6, label="no flare")
    plt.hist(scores[y == 1], bins=bins, alpha=0.6, label="flare")
    plt.axvline(0, color="black", linestyle="--", label="t = 0 (default)")
    plt.axvline(best_t, color="red", label="best t")

    plt.yscale("log")                                 # flares are rare, so use a log scale
    plt.xlabel("score f(x)")
    plt.ylabel("number of rows (log scale)")
    plt.title(title)
    plt.legend()
    plt.xlim(low, high)                               # zoom to where this model's scores are
    plt.ticklabel_format(axis="x", useOffset=False, style="plain")  # show full tick numbers


def plot_tss_bars(labels, values):
    """Bar chart of TSS for each model and threshold choice."""
    plt.bar(labels, values)
    plt.ylabel("validation TSS")
    plt.ylim(0, 1)
    for i, v in enumerate(values):
        plt.text(i, v + 0.02, round(v, 3), ha="center")