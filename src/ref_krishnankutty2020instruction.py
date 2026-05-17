import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
from scipy.signal import resample




def make_ccpi_dataset(x_list, y, ccpi, N):
    idx = np.where(ccpi == N)[0]

    X = np.asarray([
        x_list[i].reshape(-1)
        for i in idx
    ], dtype=float)

    Y = y[idx]
    return X, Y

def cycles_to_instructions(x, y, addr):
    x = np.asarray(x)[:,480:680]
    x = resample(x, 50, axis=1)
    y = np.asarray(y, dtype=np.int_)
    addr = np.asarray(addr)

    instr_x = []
    instr_y = []
    instr_addr = []
    instr_ccpi = []

    start = 0

    for i in range(1, len(y) + 1):
        boundary = (
            i == len(y)
            or y[i] != y[start]
            or addr[i] != addr[start]
        )

        if boundary:
            instr_x.append(x[start:i])
            instr_y.append(y[start])
            instr_addr.append(addr[start])
            instr_ccpi.append(i - start)
            start = i

    return (
        instr_x,
        np.asarray(instr_y, dtype=np.int_),
        np.asarray(instr_addr),
        np.asarray(instr_ccpi, dtype=np.int_),
    )


def load_instruction_data(train_file_names, test_file_names, k):
    x_train = []
    y_train = []
    addr_train = []
    ccpi_train = []

    x_test = []
    y_test = []
    addr_test = []
    ccpi_test = []

    for f in train_file_names:
        data_path = "Data/Device0/data/" + f + "_data.txt"
        labels_path = "Data/Device0/labels/" + f + "_labels.txt"
        addr_path = "Data/Device0/mem_address/" + f + "_mem_address.txt"

        x = np.loadtxt(data_path)
        y = np.loadtxt(labels_path, dtype=np.int_)
        addr = np.loadtxt(addr_path, dtype=np.int_)

        xi, yi, ai, ci = cycles_to_instructions(x, y, addr)

        x_train.extend(xi)
        y_train.append(yi)
        addr_train.append(ai)
        ccpi_train.append(ci)

    for f in test_file_names:
        data_path = "Data/Device" + str(k) + "/data/" + f + "_data.txt"
        labels_path = "Data/Device" + str(k) + "/labels/" + f + "_labels.txt"
        addr_path = "Data/Device" + str(k) + "/mem_address/" + f + "_mem_address.txt"

        x = np.loadtxt(data_path)
        y = np.loadtxt(labels_path, dtype=np.int_)
        addr = np.loadtxt(addr_path, dtype=np.int_)

        xi, yi, ai, ci = cycles_to_instructions(x, y, addr)

        x_test.extend(xi)
        y_test.append(yi)
        addr_test.append(ai)
        ccpi_test.append(ci)

    y_train = np.concatenate(y_train, axis=0)
    addr_train = np.concatenate(addr_train, axis=0)
    ccpi_train = np.concatenate(ccpi_train, axis=0)

    y_test = np.concatenate(y_test, axis=0)
    addr_test = np.concatenate(addr_test, axis=0)
    ccpi_test = np.concatenate(ccpi_test, axis=0)

    return x_train, x_test, y_train, y_test, addr_train, addr_test, ccpi_train, ccpi_test

def train_fine_grained_per_ccpi(train_data, train_labels, train_ccpi):
    classifiers_by_ccpi = {}

    for N in sorted(np.unique(train_ccpi)):
        X_train_N, y_train_N = make_ccpi_dataset(train_data, train_labels, train_ccpi, N)

        if len(np.unique(y_train_N)) < 2:
            continue

        clf = fit_instruction_svm(X_train_N, y_train_N, C=1.0, kernel="linear")

        classifiers_by_ccpi[N] = clf

    return classifiers_by_ccpi


def evaluate_fine_grained_per_ccpi(
        classifiers_by_ccpi,
        test_data,
        test_labels,
        test_ccpi
    ):
    all_pred = []
    all_true = []

    for N in sorted(np.unique(test_ccpi)):
        if N not in classifiers_by_ccpi:
            continue

        X_test_N, y_test_N = make_ccpi_dataset(test_data, test_labels, test_ccpi, N)

        clf = classifiers_by_ccpi[N]
        pred_N = clf.predict(X_test_N)

        acc_N = np.mean(pred_N == y_test_N)

        all_pred.append(pred_N)
        all_true.append(y_test_N)

    all_pred = np.concatenate(all_pred)
    all_true = np.concatenate(all_true)

    total_acc = np.mean(all_pred == all_true)
    print(f"Overall fine-grained accuracy: {total_acc:.4f}")

    return total_acc

def align_by_xcorr(x, ref, max_shift):

    x = np.asarray(x, dtype=float).ravel()
    ref = np.asarray(ref, dtype=float).ravel()

    start = (ref.size - x.size) // 2
    ref_seg = ref[start:start + x.size]

    lags = np.arange(-max_shift, max_shift + 1)
    best_lag = 0
    best_score = -np.inf

    for lag in lags:
        if lag < 0:
            xs = x[-lag:]
            rs = ref_seg[:xs.size]
        elif lag > 0:
            rs = ref_seg[lag:]
            xs = x[:rs.size]
        else:
            xs = x
            rs = ref_seg

        score = float(np.dot(xs, rs))
        if score > best_score:
            best_score = score
            best_lag = lag

    if best_lag < 0:
        aligned = np.pad(x[-best_lag:], (0, -best_lag), mode="edge")
    elif best_lag > 0:
        aligned = np.pad(x[:-best_lag], (best_lag, 0), mode="edge")
    else:
        aligned = x.copy()

    return aligned

def normalize_template_book(templates_by_len):
    return {
        int(N): np.asarray(T, dtype=float)
        for N, T in templates_by_len.items()
    }


def available_template_lengths(template_book):
    return sorted(template_book.keys())


def min_template_dist(template_book, window, N):
    window = np.asarray(window, dtype=float).ravel()
    T = template_book[N]

    w2 = np.dot(window, window)
    t2 = np.sum(T * T, axis=1)
    dots = T @ window
    d2 = t2 + w2 - 2.0 * dots
    return float(np.sqrt(max(np.min(d2), 0.0)))


def precompute_template_costs(template_book, D):
    D = np.asarray(D, dtype=float)

    K, f = D.shape
    costs = {}

    for N in available_template_lengths(template_book):
        arr = np.full((K + 1,), np.inf, dtype=float)

        for O in range(0, K - N + 1):
            window = D[O:O + N].reshape(-1)
            arr[O] = min_template_dist(template_book, window, N)

        costs[N] = arr

    return costs


def segment_trace(D, template_book, Lwin=6):
    D = np.asarray(D, dtype=float)

    K = D.shape[0]
    costs = precompute_template_costs(template_book, D)

    dp = np.full((K + 1,), np.inf, dtype=float)
    prev = np.full((K + 1,), -1, dtype=int)
    prevN = np.full((K + 1,), -1, dtype=int)

    dp[0] = 0.0

    for t in range(0, K):
        if not np.isfinite(dp[t]):
            continue

        for N in range(1, Lwin + 1):
            if N not in costs:
                continue
            if t + N > K:
                continue
            c = costs[N][t]
            if not np.isfinite(c):
                continue
            cand = dp[t] + c
            if cand < dp[t + N]:
                dp[t + N] = cand
                prev[t + N] = t
                prevN[t + N] = N

    lengths = []
    segments = []

    cur = K
    while cur > 0:
        p = int(prev[cur])
        N = int(prevN[cur])
        segments.append((p, cur))
        lengths.append(N)
        cur = p

    segments.reverse()
    lengths.reverse()
    return segments, lengths, float(dp[K])


def make_instruction_svm(C=1.0, kernel="rbf"):
    return Pipeline([
        ("scaler", StandardScaler()),
        ("svm", SVC(C=C, kernel=kernel))
    ])


def fit_instruction_svm(X, y, C=1.0, kernel="rbf"):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    model = make_instruction_svm(C=C, kernel=kernel)
    model.fit(X, y)
    return model


def predict_instruction_svm(model, X):
    X = np.asarray(X, dtype=float)
    return model.predict(X)


def score_instruction_svm(model, X, y):
    y = np.asarray(y)
    pred = predict_instruction_svm(model, X)
    return float(accuracy_score(y, pred))


def classify_sequence_trace(D_cycles, template_book, classifiers_by_ccpi, Lwin=6):
    segments, lengths, _ = segment_trace(D_cycles, template_book, Lwin=Lwin)

    pred_labels = []

    for (s, e), N in zip(segments, lengths):
        seg_flat = D_cycles[s:e].reshape(1, -1)
        pred = classifiers_by_ccpi[N].predict(seg_flat)[0]
        pred_labels.append(pred)

    return pred_labels, segments, lengths

def build_template_book(train_data, train_ccpi):
    templates_by_len = {}

    for N in sorted(np.unique(train_ccpi)):
        X_N = [
            seg.reshape(-1)
            for seg, c in zip(train_data, train_ccpi)
            if c == N
        ]

        if len(X_N) == 0:
            continue

        templates_by_len[int(N)] = np.asarray(X_N, dtype=float)

    return normalize_template_book(templates_by_len)
