import numpy as np



def load_data(train_file_names, test_file_names, k):
    x_train = []
    y_train = []
    pid_train = []

    x_test = []
    y_test = []
    pid_test = []

    for pid, f in enumerate(train_file_names):
        PowerTrace_path = "Data/Device0/data/" + f + "_data.txt"
        Labels_path = "Data/Device0/labels/" + f + "_labels.txt"

        x_train.append(np.loadtxt(PowerTrace_path))
        y_train.append(np.loadtxt(Labels_path, dtype=np.int_))

        pid_train.append(np.full(len(y_train[-1]), pid))
    
    for pid, f in enumerate(test_file_names):
        PowerTrace_path = "Data/Device" + str(k) + "/data/" + f + "_data.txt"
        Labels_path = "Data/Device" + str(k) + "/labels/" + f + "_labels.txt"

        x_test.append(np.loadtxt(PowerTrace_path))
        y_test.append(np.loadtxt(Labels_path, dtype=np.int_))

        pid_test.append(np.full(len(y_test[-1]), pid))

    return x_train, x_test, y_train, y_test, pid_train, pid_test








