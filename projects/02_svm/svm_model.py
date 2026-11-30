from sklearn.svm import SVC

def train_svm(X, y, C=1.0, class_weight=None):
    model = SVC(kernel="linear", C=C, class_weight=class_weight)
    model.fit(X, y)
    return model

def get_scores(model, X):
    return model.decision_function(X)