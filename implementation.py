import numpy as np
import matplotlib.pyplot as plt
from sklearn.svm import OneClassSVM, SVC
from sklearn.cluster import KMeans
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.model_selection import train_test_split
from tqdm import tqdm
import os

# Import dataset-related functions from data_utils
from data_utils import (
    load_and_preprocess,
    generate_attacks,
    save_metrics_report,
    plot_confusion_matrix,
    plot_roc_curve,
)


def one_class_svm_experiment(daily_data):
    print("\n--- Starting One-Class SVM Experiment (15-min) ---")
    output_dir = "results/one_class_svm"
    os.makedirs(output_dir, exist_ok=True)

    all_y_true = []
    all_y_pred = []
    all_y_scores = []

    for customer, data in tqdm(daily_data.items(), desc="Running OCSVM"):
        scaler = MinMaxScaler(feature_range=(-1, 1))
        scaled_data = scaler.fit_transform(data)

        train_data, test_normal = train_test_split(
            scaled_data, test_size=1 / 7, random_state=42, shuffle=False
        )

        test_attacks_list = generate_attacks(test_normal)
        test_attacks = np.vstack(test_attacks_list)

        model = OneClassSVM(kernel="rbf", nu=0.1, gamma="scale")
        model.fit(train_data)

        pred_normal = model.predict(test_normal)
        pred_attacks = model.predict(test_attacks)

        score_normal = model.decision_function(test_normal)
        score_attacks = model.decision_function(test_attacks)

        y_true = [1] * len(test_normal) + [0] * len(test_attacks)
        y_pred = [
            1 if p == 1 else 0 for p in np.concatenate([pred_normal, pred_attacks])
        ]
        y_scores = np.concatenate([score_normal, score_attacks])

        all_y_true.extend(y_true)
        all_y_pred.extend(y_pred)
        all_y_scores.extend(y_scores)

    save_metrics_report(all_y_true, all_y_pred, output_dir)
    plot_confusion_matrix(all_y_true, all_y_pred, output_dir, "One-Class SVM (15-min)")
    plot_roc_curve(all_y_true, all_y_scores, output_dir, "One-Class SVM (15-min)")


def multiclass_svm_experiment(daily_data):
    print("\n--- Starting Multiclass SVM Generalization Experiment ---")
    attack_names = [
        "h1 (Scale)",
        "h2 (Partial Zero)",
        "h3 (Random Scale)",
        "h4 (Random Mean)",
        "h5 (Mean)",
        "h6 (Reverse)",
    ]

    for train_attack_idx, train_attack_name in enumerate(attack_names):
        short_name = f"h{train_attack_idx + 1}"
        print(f"\nVariant: Trained on {short_name}, Validated on others")
        output_dir = f"results/multiclass_svm/trained_on_{short_name}"
        os.makedirs(output_dir, exist_ok=True)

        all_y_true = []
        all_y_pred = []

        for customer, data in tqdm(daily_data.items(), desc=f"Running {short_name}"):
            scaler = StandardScaler()
            scaled_data = scaler.fit_transform(data)

            # Clustering benign data
            max_k = 2
            kmeans = KMeans(n_clusters=max_k, random_state=42, n_init=10)
            clusters = kmeans.fit_predict(scaled_data)
            best_k = max_k

            idx_train, idx_test = train_test_split(
                np.arange(len(scaled_data)),
                test_size=0.2,
                random_state=42,
                shuffle=False,
            )

            train_normal = scaled_data[idx_train]
            train_labels = clusters[idx_train]

            test_normal = scaled_data[idx_test]
            test_labels_true = clusters[idx_test]

            # Attacks for training (Only one type)
            train_attacks_list = generate_attacks(train_normal)
            train_attack_one = train_attacks_list[train_attack_idx]
            train_attacks_labels = np.full(len(train_attack_one), best_k)

            X_train = np.vstack([train_normal, train_attack_one])
            y_train = np.concatenate([train_labels, train_attacks_labels])

            # Attacks for testing (All except the training one)
            test_attacks_list = generate_attacks(test_normal)
            test_attacks_others = [
                test_attacks_list[i]
                for i in range(len(test_attacks_list))
                if i != train_attack_idx
            ]
            test_attacks_others_stacked = np.vstack(test_attacks_others)
            test_attacks_labels_true = np.full(len(test_attacks_others_stacked), best_k)

            X_test = np.vstack([test_normal, test_attacks_others_stacked])
            y_test_true = np.concatenate([test_labels_true, test_attacks_labels_true])

            clf = SVC(kernel="rbf", C=50, probability=True, random_state=42)
            clf.fit(X_train, y_train)
            y_test_pred = clf.predict(X_test)

            # Binary mapping
            y_test_true_bin = [1 if y < best_k else 0 for y in y_test_true]
            y_test_pred_bin = [1 if y < best_k else 0 for y in y_test_pred]

            all_y_true.extend(y_test_true_bin)
            all_y_pred.extend(y_test_pred_bin)

        save_metrics_report(all_y_true, all_y_pred, output_dir)
        plot_confusion_matrix(
            all_y_true, all_y_pred, output_dir, f"SVM trained on {short_name}"
        )
        print(f"Results saved in {output_dir}")


def main():
    dataset_path = "LD2011_2014.csv"
    daily_data = load_and_preprocess(dataset_path, num_customers=300)

    if not daily_data:
        print("No valid customer data found.")
        return

    one_class_svm_experiment(daily_data)
    # multiclass_svm_experiment(daily_data)
    print("\nAll experiments completed successfully.")


if __name__ == "__main__":
    main()
