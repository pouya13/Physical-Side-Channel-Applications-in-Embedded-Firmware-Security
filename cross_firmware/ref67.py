import numpy as np
import pywt
from scipy import signal
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis



def build_raw_traces(programs, program_labels):

    raw_traces = {}
    for prog, lab in zip(programs, program_labels):
        prog = np.asarray(prog)
        lab = int(np.asarray(lab).reshape(-1)[0])
        raw_traces.setdefault(lab, []).append(prog)

    return raw_traces


def flatten_programs_to_traces(programs, program_labels):

    X_list = []
    y_list = []

    for prog, lab in zip(programs, program_labels):
        prog = np.asarray(prog)
        if isinstance(lab, np.ndarray):
            lab = int(lab.reshape(-1)[0])
        else:
            lab = int(lab)

        X_list.append(prog)
        y_list.append(np.full((prog.shape[0],), lab, dtype=int))

    return np.concatenate(X_list, axis=0), np.concatenate(y_list, axis=0)


def cwt_abs(traces):

    N, T = traces.shape
    S = 50
    out = np.empty((N, S, T), dtype=np.float32)

    for i in range(N):
        coeff, _ = pywt.cwt(traces[i], np.arange(1, 51), "morl", method="fft")
        out[i] = np.abs(coeff).astype(np.float32)

    return out


def mean_var_map(coeffs):

    mu = coeffs.mean(axis=0)
    var = coeffs.var(axis=0, ddof=1)

    return mu, var


def kl_map_gaussian(mu0, var0, mu1, var1, eps=1e-12):

    v0 = np.maximum(var0, eps)
    v1 = np.maximum(var1, eps)

    return 0.5 * (np.log(v1 / v0) + (v0 + (mu0 - mu1) ** 2) / v1 - 1.0)


def kl_map_symmetric(mu0, var0, mu1, var1):
    return 0.5 * (kl_map_gaussian(mu0, var0, mu1, var1) + kl_map_gaussian(mu1, var1, mu0, var0))


def not_varying_mask(class_program_coeffs, kl_th):

    P = len(class_program_coeffs)
    mus, vars_ = [], []

    for prog in class_program_coeffs:
        mu, var = mean_var_map(prog)
        mus.append(mu)
        vars_.append(var)

    mask = np.ones_like(mus[0], dtype=bool)

    for m in range(P):
        for n in range(m + 1, P):
            kl = kl_map_gaussian(mus[m], vars_[m], mus[n], vars_[n])
            mask &= (kl < kl_th)

    return mask


def top_k_peaks_2d(score_map, candidate_mask, k, min_distance=3):

    S, T = score_map.shape
    peaks = []

    for j in range(S):
        row = np.where(candidate_mask[j], score_map[j], 0.0)

        idxs, _ = signal.find_peaks(row, distance=min_distance)
        for kk in idxs:
            if candidate_mask[j, kk]:
                peaks.append((j, kk, float(score_map[j, kk])))

    peaks.sort(key=lambda x: x[2], reverse=True)
    
    return [(j, kk) for (j, kk, _v) in peaks[:k]]


def dnv_points_for_pair(classA, classB, kl_within_th, top_k):

    nvp_a = not_varying_mask(classA, kl_within_th)
    nvp_b = not_varying_mask(classB, kl_within_th)
    candidate = nvp_a & nvp_b

    A_all = np.concatenate(classA, axis=0)
    B_all = np.concatenate(classB, axis=0)

    muA, varA = mean_var_map(A_all)
    muB, varB = mean_var_map(B_all)

    between = kl_map_symmetric(muA, varA, muB, varB)

    return top_k_peaks_2d(between, candidate, k=top_k)


def union_points_all_pairs(classes, kl_within_th, top_k_per_pair):

    labels = sorted(classes.keys())
    points = set()

    for i in range(len(labels)):
        for j in range(i + 1, len(labels)):
            a, b = labels[i], labels[j]
            pair_pts = dnv_points_for_pair(classes[a], classes[b],
                                           kl_within_th=kl_within_th,
                                           top_k=top_k_per_pair)
            for pt in pair_pts:
                points.add(pt)

    return sorted(points, key=lambda x: (x[0], x[1]))


def features_from_points(coeffs, points):

    N = coeffs.shape[0]
    X = np.empty((N, len(points)), dtype=np.float32)
    for idx, (j, k) in enumerate(points):
        X[:, idx] = coeffs[:, j, k]
    
    return X


def train_qda_model(all_coeffs_by_label, points, n_pca=43):

    labels = sorted(all_coeffs_by_label.keys())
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

    pca = PCA(n_components=min(n_pca, Xn.shape[1]), random_state=0)
    Xp = pca.fit_transform(Xn)

    clf = QuadraticDiscriminantAnalysis(solver="eigen",
                                        shrinkage="auto",
                                        store_covariance=False)
                                        # reg_param=0.1
    clf.fit(Xp, y)

    return (points, scaler, pca, clf, label_to_id, id_to_label)


def predict(model, coeffs):

    X = features_from_points(coeffs, model[0])
    Xn = model[1].transform(X)
    Xp = model[2].transform(Xn)
    pred_ids = model[3].predict(Xp)
    return [model[5][int(i)] for i in pred_ids]
