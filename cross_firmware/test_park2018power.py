import numpy as np
from dataloader import load_data
from ref_park2018power import (
    cwt_abs,
    labels_to_groups,
    predict,
    select_points,
    train_qda_model,
)
from sklearn.model_selection import train_test_split
from scipy.signal import resample


def run_park2018power(train_data, train_labels, test_data, test_labels, train_pid):

    train_data = np.concatenate(train_data, axis=0)
    train_labels = np.concatenate(train_labels, axis=0)
    train_pid = np.concatenate(train_pid, axis=0)

    test_data = np.concatenate(test_data, axis=0)
    test_labels = np.concatenate(test_labels, axis=0)
    
    group_training_labels = labels_to_groups(train_labels)
    group_test_labels = labels_to_groups(test_labels)

    downsampled_train_data = resample(train_data[:,160:690], 490, axis=1)
    downsampled_test_data = resample(test_data[:,160:690], 490, axis=1)

    train_cwt = cwt_abs(downsampled_train_data)
    test_cwt  = cwt_abs(downsampled_test_data)
    
    points = select_points(train_cwt, group_training_labels, train_pid, kl_th=0.005, top_k=5)
    coeffs_by_group = {
        group: train_cwt[group_training_labels == group]
        for group in np.unique(group_training_labels)
    }
    model = train_qda_model(coeffs_by_group, points, n_pca=43)
    group_preds = np.asarray(predict(model, test_cwt))

    acc = (group_preds == group_test_labels).mean()
    print(f"Group-level test accuracy: {acc:.4f}")


def main():
    file_names = ['CMSIS_DotProduct', 'mbedtls_md5', 'sqrt_1e6', 'mbedtls_sha256', 'CMSIS_ClassMarks', 'mbedtls_sha3_512',
                'sha256', 'gcd_3582_36', 'CMSIS_Convolution', 'CMSIS_FIR', 'jsonParser', 'matmul', 'fib_10', 'sort',
                'CMSIS_Variance', 'CMSIS_SinCos', 'mbedtls_aes', 'aes', 'lz4_580', 'CMSIS_Matrix']
    
    for _ in range(5):
        train_file_names, test_file_names = train_test_split(file_names, test_size=0.2)

        print(test_file_names)

        train_data, test_data, train_labels, test_labels, train_pid, _ = load_data(train_file_names, test_file_names, 0)
        run_park2018power(train_data, train_labels, test_data, test_labels, train_pid)

        print("--------------------------------------------------")
        del train_data, test_data, train_labels, test_labels, train_file_names, test_file_names

if __name__ == "__main__":
    main()
