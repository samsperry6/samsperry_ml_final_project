import pandas as pd


def load_data(path, label_col, drop_cols=()):
    df = pd.read_csv(path)
    y = df[label_col]
    X = df.drop(columns=[label_col] + list(drop_cols))
    return X, y

def check_data(name, X, y):
    n_rows = len(y)                      
    n_flares = y.sum()                   # flares are 1, adding up the 1s 
    percent = 100 * n_flares / n_rows    # flares as a percent of all rows
    print(name, "-", n_rows, "rows,", X.shape[1], "features,",
          n_flares, "flares (", round(percent, 2), "% )")

# rescale columns with training mean and std
from sklearn.preprocessing import StandardScaler

def standardize(X_train, X_val, X_test):
    scaler = StandardScaler()
    scaler.fit(X_train)                    # training mean and std 
    X_train_s = scaler.transform(X_train)  
    X_val_s = scaler.transform(X_val)
    X_test_s = scaler.transform(X_test)
    return X_train_s, X_val_s, X_test_s
    