from dataclasses import dataclass
import numpy as np
import pywt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler


def compute_max_scale(fm, sampling_period, clock_freq_hz, c_num_instructions_combined):
    return fm / (sampling_period * (clock_freq_hz / c_num_instructions_combined))


def cwt_transform_traces(traces, scales, wavelet="mexh"):

    traces = np.asarray(traces, dtype=np.float32)
    N, T = traces.shape
    S = len(scales)

    out = np.empty((N, S, T), dtype=np.float32)
    for i in range(N):
        coeffs, _freqs = pywt.cwt(traces[i], scales, wavelet)
        out[i] = coeffs.astype(np.float32)
    
    return out


def flatten_cwt(cwt_coeffs):

    N = cwt_coeffs.shape[0]

    return cwt_coeffs.reshape(N, -1)


def _histogram_prob(x, bins=50, eps=1e-12):

    hist, _ = np.histogram(x, bins=bins, density=False)
    p = hist.astype(np.float64) + eps
    p /= p.sum()

    return p


def kld_discrete(p, q):
    return float(np.sum(p * np.log2(p / q)))


def calc_kld_for_all_points(group_a, group_b, bins=50):

    group_a = np.asarray(group_a)
    group_b = np.asarray(group_b)
    F = group_a.shape[1]
    out = np.zeros(F, dtype=np.float64)

    for j in range(F):
        p = _histogram_prob(group_a[:, j], bins=bins)
        q = _histogram_prob(group_b[:, j], bins=bins)
        out[j] = kld_discrete(p, q)
    
    return out


def extract_points_by_threshold(kld_values_over_folds, th_kld, th_fold, mode):

    if mode == "unique":
        passes = (kld_values_over_folds < th_kld)
    else:
        passes = (kld_values_over_folds > th_kld)

    pass_counts = passes.sum(axis=0)
    return np.where(pass_counts >= th_fold)[0]


@dataclass
class KLDFeatureExtractor:

    divider: int = 3
    foldnum: int = 10
    th_kld_unique: float = 0.2
    th_kld_distinct: float = 0.2
    th_fold: int = 7
    bins: int = 50
    rng_seed: int = 0

    def fit(self, X, y):

        X = np.asarray(X)
        y = np.asarray(y)
        rng = np.random.default_rng(self.rng_seed)

        classes = np.unique(y)
        selected_union: set[int] = set()

        for cls in classes:
            Xc = X[y == cls]
            N = len(Xc)
            if N < 2 * (N // self.divider + 1):
                continue

            kld_folds = []
            for _ in range(self.foldnum):
                idx = rng.permutation(N)
                Xshuf = Xc[idx]
                chunk = max(1, N // self.divider)
                group_a = Xshuf[0:chunk]
                group_b = Xshuf[chunk:2 * chunk]
                kld = calc_kld_for_all_points(group_a, group_b, bins=self.bins)
                kld_folds.append(kld)
            kld_folds = np.stack(kld_folds, axis=0)
            unique_pts = extract_points_by_threshold(
                kld_folds, th_kld=self.th_kld_unique, th_fold=self.th_fold, mode="unique"
            )

            distinct_union: set[int] = set()
            for other in classes:
                if other == cls:
                    continue
                Xo = X[y == other]
                M = min(len(Xc), len(Xo))
                if M < 1:
                    continue

                kld_folds = []
                for _ in range(self.foldnum):
                    idx_c = rng.permutation(len(Xc))[:M]
                    idx_o = rng.permutation(len(Xo))[:M]
                    chunk = max(1, M // self.divider)
                    group_a = Xc[idx_c][:chunk]
                    group_b = Xo[idx_o][:chunk]
                    kld = calc_kld_for_all_points(group_a, group_b, bins=self.bins)
                    kld_folds.append(kld)

                kld_folds = np.stack(kld_folds, axis=0)
                pts = extract_points_by_threshold(
                    kld_folds, th_kld=self.th_kld_distinct, th_fold=self.th_fold, mode="distinct"
                )
                distinct_union.update(pts.tolist())

            final_pts = set(unique_pts.tolist()).intersection(distinct_union)
            selected_union.update(final_pts)

        self.selected_idx_ = np.array(sorted(selected_union), dtype=np.int64)
        return self

    def transform(self, X):
        return np.asarray(X)[:, self.selected_idx_]

    def fit_transform(self, X, y):
        return self.fit(X, y).transform(X)


class ResidualMLPBlock(nn.Module):

    def __init__(self, width, dropout):
        super().__init__()
        self.fc1 = nn.Linear(width, width)
        self.bn1 = nn.BatchNorm1d(width)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Linear(width, width)
        self.bn2 = nn.BatchNorm1d(width)
        self.relu2 = nn.ReLU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        identity = x
        out = self.fc1(x)
        out = self.bn1(out)
        out = self.relu1(out)
        out = self.dropout(out)

        out = self.fc2(out)
        out = self.bn2(out)

        out = out + identity
        out = self.relu2(out)

        return out


class MLP10SCBD(nn.Module):

    def __init__(self, input_dim, num_classes, width=512, dropout=0.3):
        super().__init__()
        self.in_fc = nn.Linear(input_dim, width)
        self.in_bn = nn.BatchNorm1d(width)
        self.in_dropout = nn.Dropout(dropout)

        self.blocks = nn.Sequential(*[ResidualMLPBlock(width, dropout) for _ in range(5)])

        self.out_fc = nn.Linear(width, num_classes)

    def forward(self, x):
        x = self.in_fc(x)
        x = self.in_bn(x)
        x = torch.relu(x)
        x = self.in_dropout(x)
        x = self.blocks(x)
        logits = self.out_fc(x)

        return logits


def fit_scb_disassembler(train_data, train_labels, *, epochs=30, batch_size=256, lr=1e-3, weight_decay=1e-4, dropout=0.3, device=None):
    X = np.asarray(train_data, dtype=np.float32)
    y = np.asarray(train_labels)

    classes = np.unique(y)
    class_to_idx = {c: i for i, c in enumerate(classes)}
    y_idx = np.array([class_to_idx[v] for v in y], dtype=np.int64)

    scaler = StandardScaler()
    Xs = scaler.fit_transform(X).astype(np.float32)

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    model = MLP10SCBD(input_dim=Xs.shape[1], num_classes=len(classes), dropout=dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.CrossEntropyLoss()

    ds = TensorDataset(torch.from_numpy(Xs), torch.from_numpy(y_idx))
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=False)

    model.train()
    for _epoch in range(epochs):
        for xb, yb in dl:
            xb = xb.to(device)
            yb = yb.to(device)

            opt.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            opt.step()

    return (scaler, model.eval(), classes)


def predict_scb_disassembler(bundle, data, *, device=None):

    X = np.asarray(data, dtype=np.float32)
    Xs = bundle[0].transform(X).astype(np.float32)

    if device is None:
        device = next(bundle[1].parameters()).device.type

    with torch.no_grad():
        xb = torch.from_numpy(Xs).to(device)
        logits = bundle[1](xb)
        pred_idx = torch.argmax(logits, dim=1).cpu().numpy()

    return bundle[2][pred_idx]


def accuracy(y_true, y_pred):

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    return float((y_true == y_pred).mean())

