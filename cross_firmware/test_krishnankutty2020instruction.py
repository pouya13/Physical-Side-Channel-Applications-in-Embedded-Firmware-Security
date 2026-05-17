from ref_krishnankutty2020instruction import *
from sklearn.model_selection import train_test_split



def run_krishnankutty2020instruction(
        train_data,
        train_labels,
        test_data,
        test_labels,
        train_ccpi,
        test_ccpi
    ):
    classifiers_by_ccpi = train_fine_grained_per_ccpi(train_data, train_labels, train_ccpi)
    print("Trining done!")

    template_book = build_template_book(train_data, train_ccpi)
    print("Template done!")
    D_test = np.concatenate(test_data, axis=0)
    pred_labels, pred_segments, pred_ccpi = classify_sequence_trace(D_test, template_book, classifiers_by_ccpi, Lwin=6)

    acc = np.nan
    if len(pred_labels) == len(test_labels):
        acc = np.mean(np.asarray(pred_labels) == test_labels)
        print(f"End-to-end accuracy: {acc:.4f}")
    else:
        print("Cannot compute end-to-end accuracy because predicted segmentation count differs.")

    oracle_acc = evaluate_fine_grained_per_ccpi(classifiers_by_ccpi, test_data, test_labels, test_ccpi)
    print(f"Oracle-boundary fine-grained accuracy: {oracle_acc:.4f}")

    return classifiers_by_ccpi, acc


def main():
    file_names = ['CMSIS_DotProduct', 'mbedtls_md5', 'sqrt_1e6', 'mbedtls_sha256', 'CMSIS_ClassMarks', 'mbedtls_sha3_512',
                'sha256', 'gcd_3582_36', 'CMSIS_Convolution', 'CMSIS_FIR', 'jsonParser', 'matmul', 'fib_10', 'sort',
                'CMSIS_Variance', 'CMSIS_SinCos', 'mbedtls_aes', 'aes', 'lz4_580', 'CMSIS_Matrix']

    for i in range(5):
        train_file_names, test_file_names = train_test_split(file_names, test_size=0.2)

        print(test_file_names)

        train_data, test_data, train_labels, test_labels, _, _, train_ccpi, test_ccpi = load_instruction_data(train_file_names, test_file_names, 0)
        run_krishnankutty2020instruction(train_data, train_labels, test_data, test_labels, train_ccpi, test_ccpi)

        print("--------------------------------------------------")
        del train_data, test_data, train_labels, test_labels, train_file_names, test_file_names

if __name__ == "__main__":
    main()
