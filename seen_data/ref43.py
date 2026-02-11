import numpy as np
from dataclasses import dataclass


def compute_envelopes(X, y):
    envelopes = {}
    classes = np.unique(y)
    for c in classes:
        Xc = X[y == c]
        envelopes[c] = (Xc.min(axis=0), Xc.max(axis=0))
    
    return envelopes


def envelope_midpoint(env):
    mins, maxs = env
    return 0.5 * (mins + maxs)


def deviation_from_envelope(x, env):
    mins, maxs = env
    return np.maximum(x - maxs, 0.0) + np.maximum(mins - x, 0.0)


def topk_feature_indices_by_distance(env_a, env_b, k):
    dist = np.abs(envelope_midpoint(env_a) - envelope_midpoint(env_b))
    k = min(k, dist.size)
    return np.argsort(dist)[-k:][::-1]


@dataclass
class PairwiseModel:
    feature_idx: np.ndarray


class EnvelopeVotingClassifier:

    def __init__(self, M: int = 10):
        self.M = M
        self.envelopes_ = {}
        self.pairwise_ = {}
        self.classes_ = np.array([])

    def fit(self, X, y):

        X = np.asarray(X, dtype=float)
        y = np.asarray(y)

        self.envelopes_ = compute_envelopes(X, y)
        self.classes_ = np.unique(y)

        self.pairwise_.clear()
        for i, a in enumerate(self.classes_):
            for b in self.classes_[i + 1:]:
                env_a = self.envelopes_[a]
                env_b = self.envelopes_[b]
                idx = topk_feature_indices_by_distance(env_a, env_b, self.M)
                self.pairwise_[(a, b)] = PairwiseModel(feature_idx=idx)

        return self

    def _net_dev(self, x, c, feat_idx):
        dev = deviation_from_envelope(x, self.envelopes_[c])
        return float(dev[feat_idx].sum())

    def predict_one(self, x):
        x = np.asarray(x, dtype=float).reshape(-1)

        score = {c: 0 for c in self.classes_}

        for i, a in enumerate(self.classes_):
            for b in self.classes_[i + 1:]:
                model = self.pairwise_[(a, b)]
                nda = self._net_dev(x, a, model.feature_idx)
                ndb = self._net_dev(x, b, model.feature_idx)

                if nda >= ndb:
                    score[b] += 1
                    score[a] -= 1
                else:
                    score[a] += 1
                    score[b] -= 1

        return max(score.items(), key=lambda kv: kv[1])[0]

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        return np.array([self.predict_one(X[i]) for i in range(X.shape[0])])


class HierarchicalEnvelopeClassifier:
    def __init__(self, stages, M=10):
        self.stages = stages
        self.M = M
        self.stage_models_ = []
        self.fine_labels_ = None

    def fit(self, X, y_fine):
        X = np.asarray(X, dtype=float)
        y_fine = np.asarray(y_fine)

        self.fine_labels_ = np.unique(y_fine)
        self.stage_models_.clear()

        for stage_map in self.stages:
            y_stage = np.array([stage_map[lab] for lab in y_fine])
            model = EnvelopeVotingClassifier(M=self.M).fit(X, y_stage)
            self.stage_models_.append(model)

        return self

    def predict_one(self, x):

        x = np.asarray(x, dtype=float).reshape(-1)

        predicted_stage_labels = []
        for model in self.stage_models_:
            predicted_stage_labels.append(model.predict_one(x))

        candidates = list(self.fine_labels_)
        for s, stage_map in enumerate(self.stages):
            want = predicted_stage_labels[s]
            candidates = [c for c in candidates if stage_map[c] == want]

        if len(candidates) == 1:
            return candidates[0]

        last_stage_model = self.stage_models_[-1]
        best_c = None
        best_score = float("inf")
        for c in candidates:
            if c in last_stage_model.envelopes_:
                dev = deviation_from_envelope(x, last_stage_model.envelopes_[c]).sum()
                if dev < best_score:
                    best_score = dev
                    best_c = c

        return best_c if best_c is not None else candidates[0]

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        return np.array([self.predict_one(X[i]) for i in range(X.shape[0])])


def accuracy(y_true, y_pred):

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    return float((y_true == y_pred).mean())

