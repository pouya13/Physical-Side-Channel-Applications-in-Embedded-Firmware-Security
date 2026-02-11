from dataclasses import dataclass
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score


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


@dataclass
class TemplateBook:
    # templates_by_len: Dict[int, np.ndarray]

    def __post_init__(self):
        for N, T in self.templates_by_len.items():
            T = np.asarray(T, dtype=float)
            self.templates_by_len[N] = T

    def available_lengths(self):
        return sorted(self.templates_by_len.keys())

    def min_sq_dist(self, window, N):
        window = np.asarray(window, dtype=float).ravel()
        T = self.templates_by_len[N]

        w2 = np.dot(window, window)
        t2 = np.sum(T * T, axis=1)
        dots = T @ window
        d2 = t2 + w2 - 2.0 * dots
        return float(np.min(d2))

    def precompute_M(self, D):
        D = np.asarray(D, dtype=float)

        K, f = D.shape
        costs = {}

        for N in self.available_lengths():
            arr = np.full((K + 1,), np.inf, dtype=float)

            for O in range(0, K - N + 1):
                window = D[O:O + N].reshape(-1)
                arr[O] = self.min_sq_dist(window, N)

            costs[N] = arr

        return costs

@dataclass
class IEBDetector:
    template_book = 0
    Lwin = 0

    def segment_trace(self, D):
        D = np.asarray(D, dtype=float)

        K = D.shape[0]
        costs = self.template_book.precompute_M(D)

        dp = np.full((K + 1,), np.inf, dtype=float)
        prev = np.full((K + 1,), -1, dtype=int)
        prevN = np.full((K + 1,), -1, dtype=int)

        dp[0] = 0.0

        for t in range(0, K):
            if not np.isfinite(dp[t]):
                continue

            for N in range(1, self.Lwin + 1):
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

@dataclass
class InstructionSVM:
    C: float = 1.0
    kernel: str = "linear"

    def __post_init__(self):
        self.model = Pipeline([
            ("scaler", StandardScaler()),
            ("svm", SVC(C=self.C, kernel=self.kernel))
        ])

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        self.model.fit(X, y)
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        return self.model.predict(X)

    def score_accuracy(self, X, y):
        y = np.asarray(y)
        pred = self.predict(X)
        return float(accuracy_score(y, pred))


def classify_sequence_trace(D_cycles, template_book, segment_classifier, Lwin=6):
    detector = IEBDetector(template_book=template_book, Lwin=Lwin)
    segments, lengths, _ = detector.segment_trace(D_cycles)

    pred_labels = []
    for (s, e), N in zip(segments, lengths):
        seg_flat = D_cycles[s:e].reshape(1, -1)
        pred = segment_classifier.predict(seg_flat)[0]
        pred_labels.append(pred)

    return pred_labels, segments

