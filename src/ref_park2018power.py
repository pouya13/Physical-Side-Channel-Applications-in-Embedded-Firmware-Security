import numpy as np
import pywt
from scipy.ndimage import maximum_filter
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis


DEFAULT_CWT_SCALES = np.arange(1, 51)


def labels_to_groups(y):
    y = np.asarray(y).astype(int)
    y_group = np.empty_like(y)

    group0 = {0, 24}

    group1 = {
        1,17,29,61,65,66,90,98,116,117,118,141,146,
        96,97,113,162,
        120,40,21,145,157
    }

    group2 = {
        3,4,14,23,33,34,38,46,47,48,58,59,63,80,81,82,93,99,100,102,105,
        111,123,126,128,129,132,138,139,140,148,150,159,
        7,45,130,115,142
    }

    group3 = {
        18,20,71,72,92,106,107,112,121,122,134,136,137,
        22,28,101,
        42,43,86,88,
        41,109,143,144,
        56,57,94,110,114,124,133,135,165,
        89,91,104,
        19,161
    }

    group4 = {49,50,53,62,69,127,155,163,167}

    group5 = {5,10,13,15,25,39,75,85,153,158}

    group6 = {6,11,12,16,27,32,55,73,83,154,160,164}

    group7 = {
        2,8,9,26,30,31,35,36,37,44,51,52,54,
        67,68,74,76,77,78,79,84,95,103,108,
        119,147,149,151,152,156,166
    }

    group8 = {60,64,70,87,125,131}

    for i, lbl in enumerate(y):
        if lbl in group0:
            y_group[i] = 0
        elif lbl in group1:
            y_group[i] = 1
        elif lbl in group2:
            y_group[i] = 2
        elif lbl in group3:
            y_group[i] = 3
        elif lbl in group4:
            y_group[i] = 4
        elif lbl in group5:
            y_group[i] = 5
        elif lbl in group6:
            y_group[i] = 6
        elif lbl in group7:
            y_group[i] = 7
        elif lbl in group8:
            y_group[i] = 8
        else:
            raise ValueError(f"Unknown label: {lbl}")

    return y_group

def cwt_abs(traces, scales=None, wavelet="morl"):
    if scales is None:
        scales = DEFAULT_CWT_SCALES
    scales = np.asarray(scales)

    N, T = traces.shape
    S = len(scales)
    out = np.empty((N, S, T), dtype=np.float32)

    for i in range(N):
        coeff, _ = pywt.cwt(traces[i], scales, wavelet, method="fft")
        out[i] = np.abs(coeff).astype(np.float32)

    return out


def mean_var_map(coeffs, eps=1e-9):

    coeffs = np.asarray(coeffs, dtype=float)
    mu = coeffs.mean(axis=0)
    if coeffs.shape[0] < 2:
        var = np.zeros_like(mu)
    else:
        var = coeffs.var(axis=0, ddof=1)

    return mu, np.maximum(var, eps)


def kl_map_gaussian(mu0, var0, mu1, var1, eps=1e-12):

    v0 = np.maximum(var0, eps)
    v1 = np.maximum(var1, eps)

    return 0.5 * (np.log(v1 / v0) + (v0 + (mu0 - mu1) ** 2) / v1 - 1.0)


def kl_map_symmetric(mu0, var0, mu1, var1):
    return 0.5 * (kl_map_gaussian(mu0, var0, mu1, var1) + kl_map_gaussian(mu1, var1, mu0, var0))


def top_k_peaks_2d(score_map, candidate_mask, k, min_distance=3):

    if k <= 0:
        return []

    score_map = np.asarray(score_map, dtype=float)
    finite_score = np.where(np.isfinite(score_map), score_map, -np.inf)
    size = 2 * min_distance + 1
    local_max = finite_score == maximum_filter(
        finite_score,
        size=(size, size),
        mode="nearest",
    )

    peak_mask = candidate_mask & local_max & np.isfinite(score_map)
    coords = np.argwhere(peak_mask)

    if len(coords) == 0:
        coords = np.argwhere(candidate_mask & np.isfinite(score_map))

    ranked = sorted(coords, key=lambda idx: score_map[idx[0], idx[1]], reverse=True)
    return [(int(j), int(kk)) for j, kk in ranked[:k]]


def features_from_points(coeffs, points):

    N = coeffs.shape[0]
    X = np.empty((N, len(points)), dtype=np.float32)
    for idx, (j, k) in enumerate(points):
        X[:, idx] = coeffs[:, j, k]
    
    return X

def select_points(X_cwt, y, pid, kl_th=0.005, top_k=5, min_distance=3):

    classes = np.unique(y)
    selected = set()

    for i in range(len(classes)):
        for j in range(i+1, len(classes)):

            c1, c2 = classes[i], classes[j]

            X1 = X_cwt[y == c1]
            X2 = X_cwt[y == c2]

            pid1 = pid[y == c1]
            pid2 = pid[y == c2]

            ########## BETWEEN CLASS
            mu1, var1 = mean_var_map(X1)
            mu2, var2 = mean_var_map(X2)

            between = kl_map_symmetric(mu1, var1, mu2, var2)

            ########## WITHIN CLASS
            mask = np.ones_like(between, dtype=bool)

            for p1 in np.unique(pid1):
                for p2 in np.unique(pid1):
                    if p1 >= p2: continue

                    A = X1[pid1 == p1]
                    B = X1[pid1 == p2]

                    muA, varA = mean_var_map(A)
                    muB, varB = mean_var_map(B)

                    kl = kl_map_gaussian(muA, varA, muB, varB)
                    mask &= (kl < kl_th)

            for p1 in np.unique(pid2):
                for p2 in np.unique(pid2):
                    if p1 >= p2: continue

                    A = X2[pid2 == p1]
                    B = X2[pid2 == p2]

                    muA, varA = mean_var_map(A)
                    muB, varB = mean_var_map(B)

                    kl = kl_map_gaussian(muA, varA, muB, varB)
                    mask &= (kl < kl_th)

            ########## SELECT PEAKS
            pts = top_k_peaks_2d(
                between,
                mask,
                k=top_k,
                min_distance=min_distance,
            )

            for pt in pts:
                selected.add(pt)

    return sorted(selected)

def train_qda_model(all_coeffs_by_label, points, n_pca=43, reg_param=0.0):
    labels = [
        lab for lab in sorted(all_coeffs_by_label.keys())
        if len(all_coeffs_by_label[lab]) >= 2
    ]

    label_to_id = {lab: i for i, lab in enumerate(labels)}
    id_to_label = {i: lab for lab, i in label_to_id.items()}

    X_list, y_list = [], []
    for lab in labels:
        X_lab = features_from_points(all_coeffs_by_label[lab], points)
        y_lab = np.full((X_lab.shape[0],), label_to_id[lab], dtype=int)
        X_list.append(X_lab)
        y_list.append(y_lab)

    X = np.concatenate(X_list, axis=0)
    y = np.concatenate(y_list, axis=0)

    scaler = StandardScaler()
    Xn = scaler.fit_transform(X)

    counts = np.bincount(y)
    max_qda_features = counts.min() - 1
    n_components = min(n_pca, Xn.shape[1], Xn.shape[0] - len(labels), max_qda_features)

    pca = PCA(n_components=n_components, random_state=0)
    Xp = pca.fit_transform(Xn)

    clf = QuadraticDiscriminantAnalysis(
        store_covariance=False,
        reg_param=reg_param,
    )
    clf.fit(Xp, y)

    return (points, scaler, pca, clf, label_to_id, id_to_label)


def predict(model, coeffs):

    X = features_from_points(coeffs, model[0])
    Xn = model[1].transform(X)
    Xp = model[2].transform(Xn)
    pred_ids = model[3].predict(Xp)
    return [model[5][int(i)] for i in pred_ids]
