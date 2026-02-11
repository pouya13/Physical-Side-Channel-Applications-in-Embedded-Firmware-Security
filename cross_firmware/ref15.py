import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis


def relevance_gaussian_proxy(X, y):

    X = np.asarray(X, float)
    y = np.asarray(y)
    classes = np.unique(y)

    var_all = X.var(axis=0) + 1e-12
    vars_c = []
    for c in classes:
        Xc = X[y == c]
        vars_c.append(Xc.var(axis=0) + 1e-12)

    vars_c = np.stack(vars_c, axis=0)
    gm = np.exp(np.mean(np.log(vars_c), axis=0))
    return 0.5 * np.log(var_all / gm)


def fast_mrmr_select(X, y, k=70):

    X = np.asarray(X, float)
    N, D = X.shape
    if k > D:
        k = D

    rel = relevance_gaussian_proxy(X, y)

    Xc = X - X.mean(axis=0, keepdims=True)
    Xc /= (Xc.std(axis=0, keepdims=True) + 1e-12)
    corr = (Xc.T @ Xc) / max(1, N - 1)
    corr2 = np.clip(corr * corr, 0.0, 1.0 - 1e-12)

    red = -0.5 * np.log(1.0 - corr2)

    selected = []
    remaining = np.ones(D, dtype=bool)

    first = int(np.argmax(rel))
    selected.append(first)
    remaining[first] = False

    red_sum = red[:, first].copy()

    while len(selected) < k:
        denom = len(selected)
        score = rel - (red_sum / denom)
        score[~remaining] = -np.inf

        nxt = int(np.argmax(score))
        selected.append(nxt)
        remaining[nxt] = False
        red_sum += red[:, nxt]

    return selected


def minmax_fit_transform(train_x, test_x):
    scaler = MinMaxScaler()
    return scaler.fit_transform(train_x), scaler.transform(test_x), scaler


def split_two_channels(x):
    d = x.shape[1]
    w = d // 2
    return x[:, :w], x[:, w:]


def compute_alphas_and_combine_fast(train_x, train_y, test_x, grid=21):

    H1_tr, H2_tr = split_two_channels(train_x)
    H1_te, H2_te = split_two_channels(test_x)
    w = H1_tr.shape[1]

    alphas = np.zeros(w, float)
    Z_tr = np.zeros_like(H1_tr, float)
    Z_te = np.zeros_like(H1_te, float)

    alpha_grid = np.linspace(0, 1, grid)

    for k in range(w):
        h1 = H1_tr[:, k]
        h2 = H2_tr[:, k]

        best_a, best_score = 0.5, -np.inf
        for a in alpha_grid:
            z = a * h1 + (1 - a) * h2
            s = relevance_gaussian_proxy(z.reshape(-1, 1), train_y)[0]
            if s > best_score:
                best_score = s
                best_a = a

        alphas[k] = best_a
        Z_tr[:, k] = best_a * H1_tr[:, k] + (1 - best_a) * H2_tr[:, k]
        Z_te[:, k] = best_a * H1_te[:, k] + (1 - best_a) * H2_te[:, k]

    return Z_tr, Z_te, alphas


def filter_classes_for_qda(X, y, min_count=2):

    y = np.asarray(y)
    unique, counts = np.unique(y, return_counts=True)
    removed = unique[counts < min_count]
    keep = unique[counts >= min_count]

    mask = np.isin(y, keep)
    return X[mask], y[mask], removed


class SelfEnhancingQDA:

    def __init__(self, reg_param=1e-3):
        self.reg_param = reg_param
        self.classes_ = None
        self.mu_ = {}
        self.cov_ = {}
        self.prior_ = {}

    def fit(self, X, y):
        X = np.asarray(X, float)
        y = np.asarray(y)

        self.classes_ = np.unique(y)
        for c in self.classes_:
            Xc = X[y == c]
            self.prior_[c] = float(len(Xc) / len(X))
            self.mu_[c] = Xc.mean(axis=0)
            cov = np.cov(Xc, rowvar=False)
            if cov.ndim == 0:
                cov = np.array([[float(cov)]])
            cov = cov + self.reg_param * np.eye(X.shape[1])
            self.cov_[c] = cov
        return self

    def _score_one(self, z):
        z = np.asarray(z, float).reshape(-1, 1)
        d = z.shape[0]

        best_c, best_s = None, -np.inf
        for c in self.classes_:
            mu = np.asarray(self.mu_[c], float).reshape(-1, 1)

            cov = np.asarray(self.cov_[c], float)
            cov = cov + self.reg_param * np.eye(d)

            sign, logdet = np.linalg.slogdet(cov)
            if sign <= 0:
                cov = cov + (10 * self.reg_param) * np.eye(d)
                sign, logdet = np.linalg.slogdet(cov)

            inv = np.linalg.inv(cov)

            diff = z - mu
            quad = (diff.T @ inv @ diff).item()

            prior = self.prior_.get(c, 1.0 / max(1, len(self.classes_)))
            s = np.log(prior + 1e-12) - 0.5 * logdet - 0.5 * quad

            if s > best_s:
                best_s = s
                best_c = c

        return best_c

    def update_one(self, z, y_hat, theta):
        z = np.asarray(z, float).reshape(-1)
        mu = self.mu_[y_hat]
        cov = self.cov_[y_hat]

        mu_new = (1 - theta) * mu + theta * z
        dz = (z - mu).reshape(-1, 1)
        cov_new = (1 - theta) * cov + theta * (dz @ dz.T)

        self.mu_[y_hat] = mu_new
        self.cov_[y_hat] = cov_new

    def adapt_stream(self, X_stream, theta=0.01, print_every=200):
        X_stream = np.asarray(X_stream, float)
        preds = []
        for i in range(X_stream.shape[0]):
            y_hat = self._score_one(X_stream[i])
            preds.append(y_hat)
            self.update_one(X_stream[i], y_hat, theta)

        return np.array(preds)


def paper_pipeline_train_and_predict(train_data, train_labels, test_data, num_selected_features=70, theta=0.01, use_dual_channel_mix=False, reg_param=1e-3):

    train_n, test_n, scaler = minmax_fit_transform(train_data, test_data)

    if use_dual_channel_mix:
        Z_train, Z_test, alphas = compute_alphas_and_combine_fast(train_n,
                                                                  train_labels,
                                                                  test_n,
                                                                  grid=21)
        feature_space_train, feature_space_test = Z_train, Z_test
    else:
        alphas = None
        feature_space_train, feature_space_test = train_n, test_n

    selected_idx = fast_mrmr_select(feature_space_train,
                                    train_labels,
                                    k=num_selected_features)

    Xtr_sel = feature_space_train[:, selected_idx]
    Xte_sel = feature_space_test[:, selected_idx]

    Xtr_fit, ytr_fit, removed = filter_classes_for_qda(Xtr_sel, train_labels, min_count=2)

    model = SelfEnhancingQDA(reg_param=reg_param).fit(Xtr_fit, ytr_fit)

    preds = model.adapt_stream(Xte_sel, theta=theta, print_every=200)

    return {
        "predictions": preds,
        "selected_idx": selected_idx,
        "alphas": alphas,
        "scaler": scaler,
        "model": model,
        "removed_classes_from_fit": removed,
    }

