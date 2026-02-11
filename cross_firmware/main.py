from dataloader import *
from ref67 import *
from ref49 import *
from ref15 import *
from ref43 import *
from ref14 import *
from sklearn.model_selection import train_test_split
import argparse


parser = argparse.ArgumentParser()
parser.add_argument("ref", type=int, help="Reference number to reproduce")
args = parser.parse_args()


def run_ref67(train_data, train_labels, test_data, test_labels):

    raw_traces = build_raw_traces(train_data, train_labels)
    test_traces, test_labels = flatten_programs_to_traces(test_data, test_labels)

    classes_cwt = {}
    for label, prog_list in raw_traces.items():
        classes_cwt[label] = [cwt_abs(tr) for tr in prog_list]

    points = union_points_all_pairs(classes_cwt, kl_within_th=0.005, top_k_per_pair=5)

    all_coeffs_by_label = {lab: np.concatenate(progs, axis=0) for lab, progs in classes_cwt.items()}
    model_params = train_qda_model(all_coeffs_by_label, points, n_pca=43)

    test_coeffs = cwt_abs(test_traces)
    pred_labels = predict(model_params, test_coeffs)

    acc = (pred_labels == test_labels).mean()
    print(f"Test accuracy: {acc:.4f}")

def run_ref49(train_data, train_labels, test_data, test_labels):
    train_data = np.concatenate(train_data, axis=0)
    train_labels = np.concatenate(train_labels, axis=0)

    test_data = np.concatenate(test_data, axis=0)
    test_labels = np.concatenate(test_labels, axis=0)

    clf = InstructionSVM(C=1.0, kernel="linear")
    clf.fit(train_data, train_labels)
    acc = clf.score_accuracy(test_data, test_labels)
    print(f"Test accuracy: {acc:.4f}")

def run_ref15(train_data, train_labels, test_data, test_labels):
    train_data = np.concatenate(train_data, axis=0)
    train_labels = np.concatenate(train_labels, axis=0)

    test_data = np.concatenate(test_data, axis=0)
    test_labels = np.concatenate(test_labels, axis=0)

    result = paper_pipeline_train_and_predict(
        train_data, train_labels, test_data,
        num_selected_features=70,
        theta=0.01,
        use_dual_channel_mix=True,
    )
    y_pred = result["predictions"]
    
    acc = (y_pred == test_labels).mean()
    print(f"Test accuracy: {acc:.4f}")

def run_ref43(train_data, train_labels, test_data, test_labels, Hierarchical=False):

    train_data = np.concatenate(train_data, axis=0)
    train_labels = np.concatenate(train_labels, axis=0)

    test_data = np.concatenate(test_data, axis=0)
    test_labels = np.concatenate(test_labels, axis=0)

    if not(Hierarchical):
        model = EnvelopeVotingClassifier(M=10).fit(train_data, train_labels)
        pred = model.predict(test_data)
        acc = accuracy(test_labels, pred)
        print(f"Test accuracy: {acc:.4f}")

    else:
        stages = [length_map, size_map, operand_map, function_map]
        hmodel = HierarchicalEnvelopeClassifier(stages=stages, M=10).fit(train_data, train_labels)
        hpred = hmodel.predict(test_data)
        acc = accuracy(test_labels, hpred)
        print(f"Hierarchical Test accuracy: {acc:.4f}")

def run_ref14(train_data, train_labels, test_data, test_labels, Hierarchical=False):

    train_data = np.concatenate(train_data, axis=0)
    train_labels = np.concatenate(train_labels, axis=0)

    test_data = np.concatenate(test_data, axis=0)
    test_labels = np.concatenate(test_labels, axis=0)
    
    bundle = fit_scb_disassembler(train_data, train_labels, epochs=30)
    preds = predict_scb_disassembler(bundle, test_data)
    acc = accuracy(test_labels, preds)
    print(f"Test accuracy: {acc:.4f}")


def main():
    file_names = ['CMSIS_DotProduct', 'mbedtls_md5', 'sqrt_1e6', 'mbedtls_sha256', 'CMSIS_ClassMarks', 'mbedtls_sha3_512',
                'sha256', 'gcd_3582_36', 'CMSIS_Convolution', 'CMSIS_FIR', 'jsonParser', 'matmul', 'fib_10', 'sort',
                'CMSIS_Variance', 'CMSIS_SinCos', 'mbedtls_aes', 'aes', 'lz4_580', 'CMSIS_Matrix']
    
    
    for i in range(5):
        train_file_names, test_file_names = train_test_split(file_names, test_size=0.2)

        train_data, test_data, train_labels, test_labels = load_data(train_file_names, test_file_names, 0)

        if args.ref == 67:
            run_ref67(train_data, train_labels, test_data, test_labels)
        elif args.ref == 49:
            run_ref49(train_data, train_labels, test_data, test_labels)
        elif args.ref == 15:
            run_ref15(train_data, train_labels, test_data, test_labels)
        elif args.ref == 43:
            run_ref43(train_data, train_labels, test_data, test_labels)
        elif args.ref == 14:
            run_ref14(train_data, train_labels, test_data, test_labels)
        else:
            raise ValueError("Invalid reference provided")

        print("--------------------------------------------------")
        del train_data, test_data, train_labels, test_labels, train_file_names, test_file_names

if __name__ == "__main__":
    main()
