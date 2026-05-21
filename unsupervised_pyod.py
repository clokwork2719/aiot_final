import os
import warnings
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from tqdm import tqdm

from pyod.models.iforest import IForest
from pyod.models.dif import DIF

# Import dataset-related functions from data_utils
from data_utils import (
    load_and_preprocess,
    generate_attacks,
    save_metrics_report,
    plot_confusion_matrix,
    plot_roc_curve,
)


def pyod_experiment(daily_data):
    print("\n--- Starting PyOD Unsupervised Experiment (IForest & DIF) ---")

    # We will test two algorithms
    algorithms = {
        "IForest": IForest(25, contamination=0.1, random_state=42),
        # "DIF": DIF(
        #     representation_dim=16,
        #     hidden_neurons=[16, 8],
        #     contamination=0.1,
        #     random_state=42,
        # ),
    }

    for alg_name, model in algorithms.items():
        print(f"\nRunning {alg_name}...")
        output_dir = f"results/pyod_{alg_name.lower()}"
        os.makedirs(output_dir, exist_ok=True)

        all_y_true = []
        all_y_pred = []
        all_y_scores = []

        for customer, data in tqdm(daily_data.items(), desc=f"Processing {alg_name}"):
            scaler = MinMaxScaler()
            scaled_data = scaler.fit_transform(data)

            # Split: 6 days train, 1 day test
            train_data, test_normal = train_test_split(
                scaled_data,
                test_size=1 / 7,
                random_state=42,
                shuffle=False,
            )

            # Generate attacks for testing
            test_attacks_list = generate_attacks(test_normal)
            test_attacks = np.vstack(test_attacks_list)

            # Train model (unsupervised - only on benign data)
            model.fit(train_data)

            # Predict anomalies (0: normal, 1: anomaly in PyOD)
            pred_normal = model.predict(test_normal)
            pred_attacks = model.predict(test_attacks)

            # Scores (outlier scores, higher means more anomalous)
            score_normal = model.decision_function(test_normal)
            score_attacks = model.decision_function(test_attacks)

            # Labels: 1 for Normal, 0 for Malicious
            y_true = [1] * len(test_normal) + [0] * len(test_attacks)
            # PyOD predicts 1 for anomaly, 0 for normal. We invert:
            y_pred = [
                0 if p == 1 else 1 for p in np.concatenate([pred_normal, pred_attacks])
            ]
            # ROC expects score where higher = positive class.
            y_scores = -np.concatenate([score_normal, score_attacks])

            all_y_true.extend(y_true)
            all_y_pred.extend(y_pred)
            all_y_scores.extend(y_scores)

        save_metrics_report(all_y_true, all_y_pred, output_dir)
        plot_confusion_matrix(
            all_y_true, all_y_pred, output_dir, f"{alg_name} (Unsupervised)"
        )
        plot_roc_curve(
            all_y_true, all_y_scores, output_dir, f"{alg_name} (Unsupervised)"
        )
        print(f"Results for {alg_name} saved in {output_dir}")


def main():
    dataset_path = "LD2011_2014.csv"
    # Use same number of customers for fair comparison
    daily_data = load_and_preprocess(dataset_path, num_customers=300)

    if not daily_data:
        print("No valid customer data found.")
        return

    pyod_experiment(daily_data)
    print("\nPyOD experiments completed successfully.")


if __name__ == "__main__":
    warnings.filterwarnings(
        "ignore", category=UserWarning, module="torch.utils.data.dataloader"
    )
    main()
