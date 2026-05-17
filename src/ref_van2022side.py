import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis



# LDA functions

def LDA_train(data, labels):
    clf = LinearDiscriminantAnalysis()
    clf.fit(data, labels)

    return clf

def LDA_test(data, labels, clf):
    return clf.score(data, labels)

# QDA functions

def QDA_train(data, labels, reg_param=0.0):
    clf = QuadraticDiscriminantAnalysis(reg_param=reg_param)
    clf.fit(data, labels)

    return clf

def QDA_test(data, labels, clf):
    return clf.score(data, labels)

def accuracy(y_true, y_pred):

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    return float((y_true == y_pred).mean())

# MLPNet functions

class MLPNet(nn.Module):
    def __init__(self, input_dim, num_classes):
        super(MLPNet, self).__init__()
        self.fc1 = nn.Linear(input_dim, 200)
        self.fc2 = nn.Linear(200, 200)
        self.fc3 = nn.Linear(200, 200)
        self.fc4 = nn.Linear(200, 200)
        self.fc5 = nn.Linear(200, num_classes)

    def forward(self, x):
        x = F.selu(self.fc1(x))
        x = F.selu(self.fc2(x))
        x = F.selu(self.fc3(x))
        x = F.selu(self.fc4(x))
        x = self.fc5(x)
        return x

def MLPNet_train(data,
                 labels,
                 epochs=100,
                 batch_size=256,
                 lr=1e-3,
                 weight_decay=1e-4,
                 device=None):
    
    data = np.asarray(data, dtype=np.float32)
    labels = np.asarray(labels)

    classes = np.unique(labels)
    class_to_idx = {c: i for i, c in enumerate(classes)}
    label_idx = np.array([class_to_idx[v] for v in labels], dtype=np.int64)

    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(data).astype(np.float32)

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    model = MLPNet(input_dim=scaled_data.shape[1], num_classes=len(classes)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_function = nn.CrossEntropyLoss()

    dataset = TensorDataset(torch.from_numpy(scaled_data), torch.from_numpy(label_idx))
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True)

    model.train()
    for epoch in range(epochs):
        for data_batch, label_batch in dataloader:
            data_batch = data_batch.to(device)
            label_batch = label_batch.to(device)

            optimizer.zero_grad(set_to_none=True)
            model_output = model(data_batch)
            loss = loss_function(model_output, label_batch)
            loss.backward()
            optimizer.step()

    return scaler, model.eval(), classes

def MLPNet_test(data,
                labels,
                scaler,
                model,
                classes,
                device=None):
    data = np.asarray(data, dtype=np.float32)
    scaled_data = scaler.transform(data).astype(np.float32)

    if device is None:
        device = next(model.parameters()).device.type

    with torch.no_grad():
        data_batch = torch.from_numpy(scaled_data).to(device)
        model_output = model(data_batch)
        predicted = torch.argmax(model_output, dim=1).cpu().numpy()
        
    return accuracy(labels, classes[predicted])

# ConNet functions

class ConvNet(nn.Module):
    def __init__(self, input_channels, num_classes, input_length, dropout=0.5):
        super(ConvNet, self).__init__()
        kernel_size = 20
        self.conv1 = nn.Conv1d(input_channels, 8, kernel_size=kernel_size)
        self.fc1 = nn.Linear(8 * (input_length - kernel_size + 1), 128)
        self.dropout = nn.Dropout(p=dropout)
        self.fc2 = nn.Linear(128, 128)
        self.fc3 = nn.Linear(128, num_classes)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = torch.flatten(x, start_dim=1)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x

def ConvNet_train(data,
                  labels,
                  epochs=100,
                  batch_size=256,
                  lr=1e-3,
                  weight_decay=1e-4,
                  dropout=0.5,
                  device=None):
    data = np.asarray(data, dtype=np.float32)
    labels = np.asarray(labels)

    classes = np.unique(labels)
    class_to_idx = {c: i for i, c in enumerate(classes)}
    label_idx = np.array([class_to_idx[v] for v in labels], dtype=np.int64)

    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(data).astype(np.float32)
    scaled_data = scaled_data[:, None, :]

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    model = ConvNet(
        input_channels=1,
        num_classes=len(classes),
        input_length=scaled_data.shape[2],
        dropout=dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_function = nn.CrossEntropyLoss()

    dataset = TensorDataset(torch.from_numpy(scaled_data), torch.from_numpy(label_idx))
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True)

    model.train()
    for epoch in range(epochs):
        for data_batch, label_batch in dataloader:
            data_batch = data_batch.to(device)
            label_batch = label_batch.to(device)

            optimizer.zero_grad(set_to_none=True)
            model_output = model(data_batch)
            loss = loss_function(model_output, label_batch)
            loss.backward()
            optimizer.step()

    return scaler, model.eval(), classes

def ConvNet_test(data,
                labels,
                scaler,
                model,
                classes,
                device=None):
    data = np.asarray(data, dtype=np.float32)
    scaled_data = scaler.transform(data).astype(np.float32)
    scaled_data = scaled_data[:, None, :]

    if device is None:
        device = next(model.parameters()).device.type

    with torch.no_grad():
        data_batch = torch.from_numpy(scaled_data).to(device)
        model_output = model(data_batch)
        predicted_idx = torch.argmax(model_output, dim=1).cpu().numpy()
    
    return accuracy(labels, classes[predicted_idx])
