import numpy as np
from dataloader import load_data
from ref_narimani2021side import fit_instruction_classifier, predict_model
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split


def run_narimani2021side(
    train_data,
    train_labels,
    test_data,
    test_labels,
    crop_window=(450, 700),
    stack_size=35,
    stft_window=200,
    epochs=30,
    batch_size=128,
    lr=1e-3,
):
    start, end = crop_window
    train_data = np.concatenate(train_data, axis=0)[:, start:end]
    train_labels = np.concatenate(train_labels, axis=0)

    test_data = np.concatenate(test_data, axis=0)[:, start:end]
    test_labels = np.concatenate(test_labels, axis=0)

    num_classes = int(max(np.max(train_labels), np.max(test_labels))) + 1

    model, data = fit_instruction_classifier(
        X_train_raw=train_data,
        y_train=train_labels,
        X_test_raw=test_data,
        y_test=test_labels,
        num_classes=num_classes,
        stack_size=stack_size,
        stft_window=stft_window,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
    )

    pred = predict_model(model, data["X_test_stack"])
    acc = accuracy_score(data["y_test_stack"], pred)
    print(f"Sole-model test accuracy: {acc:.4f}")


def main():
    file_names = ['CMSIS_DotProduct', 'mbedtls_md5', 'sqrt_1e6', 'mbedtls_sha256', 'CMSIS_ClassMarks', 'mbedtls_sha3_512',
                'sha256', 'gcd_3582_36', 'CMSIS_Convolution', 'CMSIS_FIR', 'jsonParser', 'matmul', 'fib_10', 'sort',
                'CMSIS_Variance', 'CMSIS_SinCos', 'mbedtls_aes', 'aes', 'lz4_580', 'CMSIS_Matrix']
    
    for _ in range(5):
        train_file_names, test_file_names = train_test_split(file_names, test_size=0.2)

        print(test_file_names)

        train_data, test_data, train_labels, test_labels, _, _ = load_data(train_file_names, test_file_names, 0)
        run_narimani2021side(train_data, train_labels, test_data, test_labels)

        print("--------------------------------------------------")
        del train_data, test_data, train_labels, test_labels, train_file_names, test_file_names


if __name__ == "__main__":
    main()
