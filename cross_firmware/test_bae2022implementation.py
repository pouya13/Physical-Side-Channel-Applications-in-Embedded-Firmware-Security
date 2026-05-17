import numpy as np
import pywt
from dataloader import load_data
from ref_bae2022implementation import (
    accuracy,
    compute_cwt_features,
    compute_cwt_scales,
    compute_max_scale,
    fit_scb_disassembler,
    fit_transform_kld_features,
    flatten_cwt,
    predict_scb_disassembler,
    transform_kld_features,
)
from sklearn.model_selection import train_test_split


def run_bae2022implementation(
    train_data,
    train_labels,
    test_data,
    test_labels,
    crop_window=(310, 1000),
    num_scales=100,
    clock_freq_hz=7.38e6,
    c_num_instructions_combined=4,
    epochs=30,
):

    sampling_rate_hz = 1.25e9

    fm = pywt.central_frequency("mexh")
    sampling_period = 1.0 / sampling_rate_hz

    max_scale = compute_max_scale(
        fm,
        sampling_period,
        clock_freq_hz,
        c_num_instructions_combined,
    )

    scales = compute_cwt_scales(max_scale, num_scales=num_scales)

    train_data = np.concatenate(train_data, axis=0)
    train_labels = np.concatenate(train_labels, axis=0)

    test_data = np.concatenate(test_data, axis=0)
    test_labels = np.concatenate(test_labels, axis=0)

    start, end = crop_window
    train_cwt = compute_cwt_features(train_data[:, start:end], widths=scales)
    test_cwt  = compute_cwt_features(test_data[:, start:end], widths=scales)

    train_flat = flatten_cwt(train_cwt)
    test_flat  = flatten_cwt(test_cwt)

    print("CWT is done!")

    train_sel, selector = fit_transform_kld_features(train_flat, train_labels)
    test_sel = transform_kld_features(selector, test_flat)

    print("KLD is done!")
    
    bundle = fit_scb_disassembler(train_sel, train_labels, epochs=epochs)
    print("Training is done!")
    preds = predict_scb_disassembler(bundle, test_sel)
    acc = accuracy(test_labels, preds)
    print(f"Test accuracy: {acc:.4f}")


def main():
    file_names = ['CMSIS_DotProduct', 'mbedtls_md5', 'sqrt_1e6', 'mbedtls_sha256', 'CMSIS_ClassMarks', 'mbedtls_sha3_512',
                'sha256', 'gcd_3582_36', 'CMSIS_Convolution', 'CMSIS_FIR', 'jsonParser', 'matmul', 'fib_10', 'sort',
                'CMSIS_Variance', 'CMSIS_SinCos', 'mbedtls_aes', 'aes', 'lz4_580', 'CMSIS_Matrix']
    
    for _ in range(5):
        train_file_names, test_file_names = train_test_split(file_names, test_size=0.2)

        print(test_file_names)

        train_data, test_data, train_labels, test_labels, _, _ = load_data(train_file_names, test_file_names, 0)
        run_bae2022implementation(train_data, train_labels, test_data, test_labels)

        print("--------------------------------------------------")
        del train_data, test_data, train_labels, test_labels, train_file_names, test_file_names

if __name__ == "__main__":
    main()
