"""Logistic regression, random forest and SVM on window statistics, behind one fit interface."""
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

from data import stats_features

MODELS = ("LogReg", "RF", "SVM")
DETERMINISTIC = ("LogReg", "SVM")  # the same data always gives the same model, so one seed is enough

SPACE = {
    "LogReg": dict(C=[0.001, 0.01, 0.1, 1.0, 10.0]),
    "RF": dict(max_depth=[10, 20, None], min_samples_leaf=[1, 2, 5, 10], max_features=["sqrt", 0.2, 0.4]),
    "SVM": dict(C=[0.1, 1.0, 10.0, 100.0], gamma=[0.003, 0.01, 0.03, 0.1]),
}


def sample_configs(name, n=8):
    rng = np.random.default_rng(0)
    space, seen = SPACE[name], []
    total = int(np.prod([len(v) for v in space.values()]))
    while len(seen) < min(n, total):
        c = {k: v[rng.integers(len(v))] for k, v in space.items()}
        if c not in seen:
            seen.append(c)
    return seen


def fit(name, cfg, X, y, tr, va, te, seed=0, weighted=True):
    Z = stats_features(X)
    mu, sd = Z[tr].mean(0), Z[tr].std(0) + 1e-6
    Z = (Z - mu) / sd
    cw = "balanced" if weighted else None
    if name == "LogReg":
        m = LogisticRegression(max_iter=500, class_weight=cw, **cfg)
    elif name == "RF":
        m = RandomForestClassifier(200, n_jobs=6, class_weight=cw, random_state=seed, **cfg)
    else:
        m = SVC(kernel="rbf", class_weight=cw, cache_size=2000, **cfg)
    m.fit(Z[tr], y[tr])
    info = {}
    if name == "RF":
        info["importance"] = m.feature_importances_.round(5).tolist()
    if name == "SVM":
        info["n_support"] = int(m.n_support_.sum())
    return m.predict(Z[va]), m.predict(Z[te]), info
