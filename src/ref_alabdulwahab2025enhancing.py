import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import MinMaxScaler



def build_sequences(X, y, seq_len):
    X = np.asarray(X)
    y = np.asarray(y)

    if len(X) <= seq_len:
        return (
            np.empty((0, seq_len) + X.shape[1:], dtype=X.dtype),
            np.empty((0,), dtype=y.dtype),
        )

    X_seq, y_seq = [], []
    for i in range(len(X) - seq_len):
        X_seq.append(X[i:i+seq_len])
        y_seq.append(y[i+seq_len])
    return np.array(X_seq), np.array(y_seq)


def reduce_traces_to_power(traces, crop_window=None):
    traces = np.asarray(traces)
    if crop_window is not None:
        start, end = crop_window
        traces = traces[:, start:end]
    return np.mean(traces, axis=1)


def build_program_sequences(program_data, program_labels, seq_len, crop_window=None):
    X_seq_all, y_seq_all = [], []

    for traces, labels in zip(program_data, program_labels):
        power = reduce_traces_to_power(traces, crop_window=crop_window)
        X_seq, y_seq = build_sequences(power, labels, seq_len)
        if len(X_seq) == 0:
            continue
        X_seq_all.append(X_seq)
        y_seq_all.append(y_seq)

    if not X_seq_all:
        return (
            np.empty((0, seq_len), dtype=np.float32),
            np.empty((0,), dtype=np.asarray(program_labels[0]).dtype if program_labels else int),
        )

    return np.concatenate(X_seq_all, axis=0), np.concatenate(y_seq_all, axis=0)

def extract_paper_features(X, window_size=10):
    alpha = 2 / (window_size + 1)
    all_features = []

    for trace in X:
        s = pd.Series(trace.astype(float))

        ewma = s.ewm(alpha=alpha, adjust=False).mean()

        wsma = s.rolling(window_size).corr(s.shift(1))
        wsma = wsma.fillna(0.0)

        n = np.arange(len(trace))
        log_term = np.log(n + 1)

        mlti_ewma = log_term * ewma.to_numpy()
        mlti_wsma = log_term * wsma.to_numpy()

        feats = np.stack(
            [s.to_numpy(), ewma.to_numpy(), wsma.to_numpy(), mlti_ewma, mlti_wsma],
            axis=-1
        )
        all_features.append(feats)

    return np.asarray(all_features, dtype=np.float32)


class InstructionDataset(Dataset):
    def __init__(self, X_features, y):
        self.X = torch.tensor(X_features, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32).view(-1, 1)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


class GRUNet(nn.Module):
    def __init__(self, input_size=5):
        super().__init__()
        self.gru1 = nn.GRU(input_size, 256, batch_first=True)
        self.gru2 = nn.GRU(256, 128, batch_first=True)
        self.gru3 = nn.GRU(128, 64, batch_first=True)
        self.fc = nn.Linear(64, 1)

    def forward(self, x):
        x, _ = self.gru1(x)
        x, _ = self.gru2(x)
        x, _ = self.gru3(x)
        x = x[:, -1, :]
        return self.fc(x)


def prepare_features(X_train, X_test, window_size=10):
    X_train = extract_paper_features(X_train, window_size)
    X_test = extract_paper_features(X_test, window_size)

    scaler = MinMaxScaler()
    n_train, t, f = X_train.shape
    n_test = X_test.shape[0]

    X_train = scaler.fit_transform(X_train.reshape(-1, f)).reshape(n_train, t, f)
    X_test = scaler.transform(X_test.reshape(-1, f)).reshape(n_test, t, f)

    return X_train, X_test, scaler


def train_gru(train_data_f, train_labels, epochs=100, lr=1e-4, clip_value=1.0, device="cpu"):
    train_ds = InstructionDataset(train_data_f, train_labels)
    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)

    model = GRUNet(input_size=5)
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    for epoch in range(epochs):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)

            optimizer.zero_grad()
            pred = model(xb)
            loss = loss_fn(pred, yb)
            loss.backward()

            torch.nn.utils.clip_grad_value_(model.parameters(), clip_value)
            optimizer.step()

    return model


@torch.no_grad()
def predict_instructions(model, X, device="cpu"):
    model.eval()
    X = torch.tensor(X, dtype=torch.float32).to(device)
    preds = model(X).cpu().numpy().ravel()
    return np.rint(preds).astype(int)

def accuracy(y_true, y_pred):

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    return float((y_true == y_pred).mean())
