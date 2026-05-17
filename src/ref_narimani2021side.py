import numpy as np
from scipy.signal import stft
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader


def stft_features(X, nperseg=200, noverlap=None):
    X = np.asarray(X)

    feats = []
    for x in X:
        _, _, Z = stft(
            x,
            nperseg=nperseg,
            noverlap=noverlap,
            boundary="zeros",
            padded=True,
        )
        feats.append(np.abs(Z).reshape(-1))

    return np.asarray(feats, dtype=np.float32)


def make_stacked_samples(
    X_feat,
    y,
    stack_size=35,
    samples_per_class=None,
    seed=0,
    drop_last=False,
):
    X_feat = np.asarray(X_feat, dtype=np.float32)
    y = np.asarray(y)

    rng = np.random.default_rng(seed)
    Xs, ys = [], []

    classes = np.unique(y)

    for c in classes:
        idx = np.where(y == c)[0]

        if len(idx) == 0:
            continue

        rng.shuffle(idx)

        if drop_last:
            n_groups = len(idx) // stack_size
        else:
            n_groups = max(1, int(np.ceil(len(idx) / stack_size)))

        if samples_per_class is not None:
            n_groups = min(n_groups, samples_per_class)

        for g in range(n_groups):
            start = g * stack_size
            end = start + stack_size
            take = idx[start:end]

            if len(take) < stack_size:
                if drop_last:
                    continue

                extra = rng.choice(idx, size=stack_size - len(take), replace=True)
                take = np.concatenate([take, extra])

            Xs.append(X_feat[take])
            ys.append(c)

    return np.asarray(Xs, dtype=np.float32), np.asarray(ys, dtype=np.int64)


class TraceDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.X[i], self.y[i]


class ResBlock1D(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()

        self.net = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False),
            nn.BatchNorm1d(out_ch),
            nn.SELU(inplace=True),
            nn.Conv1d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm1d(out_ch),
        )

        if stride != 1 or in_ch != out_ch:
            self.skip = nn.Sequential(
                nn.Conv1d(in_ch, out_ch, 1, stride=stride, bias=False),
                nn.BatchNorm1d(out_ch),
            )
        else:
            self.skip = nn.Identity()

        self.act = nn.SELU(inplace=True)

    def forward(self, x):
        return self.act(self.net(x) + self.skip(x))


class InstructionResNet1D(nn.Module):
    def __init__(self, num_classes, stack_size=35):
        super().__init__()

        self.stem = nn.Sequential(
            nn.Conv1d(stack_size, 64, 7, stride=2, padding=3, bias=False),
            nn.BatchNorm1d(64),
            nn.SELU(inplace=True),
            nn.MaxPool1d(3, stride=2, padding=1),
        )

        self.layers = nn.Sequential(
            ResBlock1D(64, 64),
            ResBlock1D(64, 64),
            ResBlock1D(64, 128, stride=2),
            ResBlock1D(128, 128),
            ResBlock1D(128, 256, stride=2),
            ResBlock1D(256, 256),
            ResBlock1D(256, 512, stride=2),
            ResBlock1D(512, 512),
        )

        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(512, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.layers(x)
        x = self.pool(x).squeeze(-1)
        return self.fc(x)


@torch.no_grad()
def evaluate_model(model, loader, device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    model.eval().to(device)

    total_loss = 0.0
    total = 0
    correct = 0

    loss_fn = nn.CrossEntropyLoss()

    for xb, yb in loader:
        xb = xb.to(device)
        yb = yb.to(device)

        logits = model(xb)
        loss = loss_fn(logits, yb)

        pred = logits.argmax(dim=1)

        total_loss += loss.item() * yb.size(0)
        correct += (pred == yb).sum().item()
        total += yb.size(0)

    return total_loss / total, correct / total


def train_model(model, train_loader, val_loader=None, epochs=20, lr=1e-3, device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    model.to(device)

    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()

    for ep in range(1, epochs + 1):
        model.train()

        total_loss = 0.0
        total = 0
        correct = 0

        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)

            opt.zero_grad()

            logits = model(xb)
            loss = loss_fn(logits, yb)

            loss.backward()
            opt.step()

            pred = logits.argmax(dim=1)

            total_loss += loss.item() * yb.size(0)
            correct += (pred == yb).sum().item()
            total += yb.size(0)

        train_loss = total_loss / total
        train_acc = correct / total

        msg = (
            f"epoch {ep:03d} | "
            f"train_loss={train_loss:.4f} | "
            f"train_acc={train_acc:.4f}"
        )

        if val_loader is not None:
            val_loss, val_acc = evaluate_model(model, val_loader, device)
            msg += f" | test_loss={val_loss:.4f} | test_acc={val_acc:.4f}"

        print(msg, flush=True)

    return model


@torch.no_grad()
def predict_model(model, X, batch_size=256, device=None):
    X = np.asarray(X, dtype=np.float32)

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    model.eval().to(device)

    loader = DataLoader(
        torch.tensor(X, dtype=torch.float32),
        batch_size=batch_size,
        shuffle=False,
    )

    preds = []

    for xb in loader:
        xb = xb.to(device)
        logits = model(xb)
        preds.append(logits.argmax(dim=1).cpu().numpy())

    return np.concatenate(preds)


def fit_instruction_classifier(
    X_train_raw,
    y_train,
    X_test_raw=None,
    y_test=None,
    num_classes=None,
    stack_size=35,
    stft_window=200,
    batch_size=128,
    epochs=20,
    lr=1e-3,
    train_drop_last=False,
    test_drop_last=False,
):
    X_train_feat = stft_features(X_train_raw, nperseg=stft_window)

    X_train_stack, y_train_stack = make_stacked_samples(
        X_train_feat,
        y_train,
        stack_size=stack_size,
        seed=0,
        drop_last=train_drop_last,
    )

    if num_classes is None:
        num_classes = int(np.max(y_train)) + 1

    print(f"train raw:   {np.asarray(X_train_raw).shape}")
    print(f"train stft:  {X_train_feat.shape}")
    print(f"train stack: {X_train_stack.shape}")
    print(f"classes:     {num_classes}")

    train_loader = DataLoader(
        TraceDataset(X_train_stack, y_train_stack),
        batch_size=batch_size,
        shuffle=True,
    )

    val_loader = None
    X_test_stack = None
    y_test_stack = None

    if X_test_raw is not None and y_test is not None:
        X_test_feat = stft_features(X_test_raw, nperseg=stft_window)

        X_test_stack, y_test_stack = make_stacked_samples(
            X_test_feat,
            y_test,
            stack_size=stack_size,
            seed=1,
            drop_last=test_drop_last,
        )

        print(f"test raw:    {np.asarray(X_test_raw).shape}")
        print(f"test stft:   {X_test_feat.shape}")
        print(f"test stack:  {X_test_stack.shape}")

        val_loader = DataLoader(
            TraceDataset(X_test_stack, y_test_stack),
            batch_size=batch_size,
            shuffle=False,
        )

    model = InstructionResNet1D(
        num_classes=num_classes,
        stack_size=stack_size,
    )

    model = train_model(
        model,
        train_loader,
        val_loader=val_loader,
        epochs=epochs,
        lr=lr,
    )

    return model, {
        "X_train_stack": X_train_stack,
        "y_train_stack": y_train_stack,
        "X_test_stack": X_test_stack,
        "y_test_stack": y_test_stack,
    }
    