import torch
from dataloader import load_data
from ref_alabdulwahab2025enhancing import (
    accuracy,
    build_program_sequences,
    predict_instructions,
    prepare_features,
    train_gru,
)
from sklearn.model_selection import train_test_split



def run_alabdulwahab2025enhancing(
    train_data,
    train_labels,
    test_data,
    test_labels,
    seq_len=50,
    crop_window=(450, 700),
    window_size=10,
    epochs=100,
    device=None,
):
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    train_data, train_labels = build_program_sequences(
        train_data,
        train_labels,
        seq_len,
        crop_window=crop_window,
    )
    test_data, test_labels = build_program_sequences(
        test_data,
        test_labels,
        seq_len,
        crop_window=crop_window,
    )

    train_data_f, test_data_f, _ = prepare_features(train_data, test_data, window_size=window_size)

    print("Feature extraction done!")

    model = train_gru(train_data_f, train_labels, epochs=epochs, device=device)

    print("Training done!")

    preds = predict_instructions(model, test_data_f, device=device)

    acc = accuracy(test_labels, preds)
    print(f"Test accuracy: {acc:.4f}")


def main():
    file_names = ['CMSIS_DotProduct', 'mbedtls_md5', 'sqrt_1e6', 'mbedtls_sha256', 'CMSIS_ClassMarks', 'mbedtls_sha3_512',
                'sha256', 'gcd_3582_36', 'CMSIS_Convolution', 'CMSIS_FIR', 'jsonParser', 'matmul', 'fib_10', 'sort',
                'CMSIS_Variance', 'CMSIS_SinCos', 'mbedtls_aes', 'aes', 'lz4_580', 'CMSIS_Matrix']
    
    for _ in range(5):
        train_file_names, test_file_names = train_test_split(file_names, test_size=0.2)

        print(test_file_names)

        train_data, test_data, train_labels, test_labels, _, _ = load_data(train_file_names, test_file_names, 2)
        run_alabdulwahab2025enhancing(train_data, train_labels, test_data, test_labels)

        print("--------------------------------------------------")
        del train_data, test_data, train_labels, test_labels, train_file_names, test_file_names

if __name__ == "__main__":
    main()
