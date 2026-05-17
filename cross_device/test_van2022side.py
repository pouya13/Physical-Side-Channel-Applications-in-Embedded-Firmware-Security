import numpy as np
from dataloader import load_data
from ref_van2022side import ConvNet_train, ConvNet_test
from sklearn.model_selection import train_test_split
from scipy.signal import resample



def run_ref_van2022side(train_data, train_labels, test_data, test_labels):
    train_data = np.concatenate(train_data, axis=0)
    train_labels = np.concatenate(train_labels, axis=0)
    test_data = np.concatenate(test_data, axis=0)
    test_labels = np.concatenate(test_labels, axis=0)

    downsampled_train_data = resample(train_data[:,160:690], 490, axis=1)
    downsampled_test_data = resample(test_data[:,160:690], 490, axis=1)

    scaler, model, classes = ConvNet_train(downsampled_train_data, train_labels)
    accuracy = ConvNet_test(downsampled_test_data, test_labels, scaler, model, classes)

    print(f"Test accuracy: {accuracy:.4f}")


def main():
    file_names = [
                'CMSIS_DotProduct', 'mbedtls_md5', 'sqrt_1e6', 'mbedtls_sha256', 'CMSIS_ClassMarks', 'mbedtls_sha3_512',
                'sha256', 'gcd_3582_36', 'CMSIS_Convolution', 'CMSIS_FIR', 'jsonParser', 'matmul', 'fib_10', 'sort',
                'CMSIS_Variance', 'CMSIS_SinCos', 'mbedtls_aes', 'aes', 'lz4_580', 'CMSIS_Matrix'
                ]
    
    for i in range(5):
        train_file_names, test_file_names = train_test_split(file_names, test_size=0.2)

        print(test_file_names)

        train_data, test_data, train_labels, test_labels, _, _ = load_data(train_file_names, test_file_names, 2)
        run_ref_van2022side(train_data, train_labels, test_data, test_labels)

        print("--------------------------------------------------")
        del train_data, test_data, train_labels, test_labels, train_file_names, test_file_names

if __name__ == "__main__":
    main()
