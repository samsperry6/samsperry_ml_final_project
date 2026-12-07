from sklearn.svm import SVC
from svm_metrics import find_best_threshold
import numpy as np

def train_svm(X, y, C=1.0, class_weight=None):
    model = SVC(kernel="linear", C=C, class_weight=class_weight)
    model.fit(X, y)
    return model

def get_scores(model, X):
    return model.decision_function(X)

def grid_over_C(X_train, y_train, X_val, y_val, C_values, class_weight=None):
    """Train one SVM per C value and report the best TSS after tuning t."""
    results = []
    for C in C_values:
        model = train_svm(X_train, y_train, C=C, class_weight=class_weight)
        scores = get_scores(model, X_val)
        best_t, best_tss = find_best_threshold(scores, y_val)
        print("C =", C, "- best threshold:", best_t, "- best TSS:", best_tss)
        results.append((C, best_t, best_tss))
    return results


def grid_over_weights(X_train, y_train, X_val, y_val, flare_weights, C=1.0):
    """Train one SVM per flare weight and report the best TSS after tuning t."""
    results = []
    for flare_weight in flare_weights:
        model = train_svm(X_train, y_train, C=C,
                          class_weight={0: 1, 1: flare_weight})
        scores = get_scores(model, X_val)
        best_t, best_tss = find_best_threshold(scores, y_val)
        print("flare weight =", flare_weight,
              "- best TSS:", round(best_tss, 3),
              "- size of w:", round(np.linalg.norm(model.coef_), 3),
              "- support vectors (no flare, flare):", model.n_support_)
        results.append((flare_weight, best_t, best_tss))
    return results