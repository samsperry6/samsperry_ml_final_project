import numpy as np


def tss_at_threshold(scores, y, t):
    y = np.array(y)
    predicted_flare = scores > t
    tp = np.sum(predicted_flare & (y == 1))
    fn = np.sum(~predicted_flare & (y == 1))
    fp = np.sum(predicted_flare & (y == 0))
    tn = np.sum(~predicted_flare & (y == 0))
    return tp / (tp + fn) - fp / (fp + tn)


def sweep_thresholds(scores, y, thresholds):
    return [tss_at_threshold(scores, y, t) for t in thresholds]


def make_thresholds(scores, n=1000):
    return np.percentile(scores, np.linspace(0, 100, n))


def find_best_threshold(scores, y, n=1000):
    thresholds = make_thresholds(scores, n)
    tss_values = sweep_thresholds(scores, y, thresholds)
    best = np.argmax(tss_values)
    return thresholds[best], tss_values[best]

def report_at_threshold(name, scores, y, t):
    """Print how many rows get flagged, flares caught, recall, false alarm rate and TSS."""
    y = np.array(y)
    flagged = scores > t
    tp = np.sum(flagged & (y == 1))
    fp = np.sum(flagged & (y == 0))
    recall = tp / np.sum(y == 1)
    false_alarm_rate = fp / np.sum(y == 0)
    print(name, "- rows flagged:", flagged.sum(),
          "- flares caught:", tp, "of", np.sum(y == 1),
          "- recall:", round(recall, 3),
          "- false alarm rate:", round(false_alarm_rate, 3),
          "- TSS:", round(recall - false_alarm_rate, 3))