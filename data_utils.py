import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_curve,
    auc,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)
from tqdm import tqdm
import os
import json

# Set aesthetic style
sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams["figure.figsize"] = (12, 8)
plt.rcParams["font.size"] = 12


def load_and_preprocess(filepath, num_customers=10):
    """
    Load UCI Electricity Load dataset and preprocess into daily vectors.
    """
    print(f"Loading dataset from {filepath}...")
    df = pd.read_csv(filepath, sep=";", decimal=",", low_memory=False)

    if df.columns[0] == "Unnamed: 0" or df.columns[0] == "":
        df.rename(columns={df.columns[0]: "timestamp"}, inplace=True)

    print("Preprocessing time (15-minute resolution)...")
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df.set_index("timestamp", inplace=True)

    customers = [c for c in df.columns if c.startswith("MT_")]
    selected_customers = customers[:num_customers]
    df = df[selected_customers]

    daily_data = {}
    for customer in tqdm(selected_customers, desc="Processing customers"):
        data = df[customer].values
        # Ensure full days (96 samples per day)
        num_days = len(data) // 96
        reshaped = data[: num_days * 96].reshape(-1, 96)

        # Filter out days with mostly zeros (e.g. > 50% zero)
        mask = np.mean(reshaped == 0, axis=1) < 0.5
        filtered = reshaped[mask]

        if len(filtered) > 100:
            daily_data[customer] = filtered

    return daily_data


def generate_attacks(benign_data):
    """
    Generate 6 types of attacks based on Jokar et al.
    Adapted for 96 features (15-min).
    Returns a list of 6 attack arrays.
    """
    if len(benign_data.shape) == 1:
        benign_data = benign_data.reshape(1, -1)

    attacks = []
    num_samples, num_features = benign_data.shape

    # h1: Scaling
    alpha = np.random.uniform(0.1, 0.8, (num_samples, 1))
    attacks.append(benign_data * alpha)

    # h2: Partial zeroing (min 1 hour = 4 samples)
    h2 = benign_data.copy()
    for i in range(num_samples):
        start = np.random.randint(0, num_features - 4)
        duration = np.random.randint(4, num_features - start + 1)
        h2[i, start : start + duration] = 0
    attacks.append(h2)

    # h3: Random scaling per sample
    gamma_t = np.random.uniform(0.1, 0.8, (num_samples, num_features))
    attacks.append(benign_data * gamma_t)

    # h4: Random percentage of daily mean
    means = np.mean(benign_data, axis=1, keepdims=True)
    gamma_t = np.random.uniform(0.1, 0.8, (num_samples, num_features))
    attacks.append(means * gamma_t)

    # h5: Constant daily mean
    attacks.append(np.tile(means, (1, num_features)))

    # h6: Reverse order
    attacks.append(np.flip(benign_data, axis=1))

    return attacks


def save_metrics_report(y_true, y_pred, folder, filename="metrics.json"):
    """
    Save classification metrics and report to a folder.
    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(
            precision_score(y_true, y_pred, average="weighted", zero_division=0)
        ),
        "recall": float(
            recall_score(y_true, y_pred, average="weighted", zero_division=0)
        ),
        "f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
    }

    with open(os.path.join(folder, filename), "w") as f:
        json.dump(metrics, f, indent=4)

    report = classification_report(y_true, y_pred, zero_division=0)
    with open(os.path.join(folder, "classification_report.txt"), "w") as f:
        f.write(report)

    return metrics


def plot_confusion_matrix(y_true, y_pred, folder, title):
    """
    Plot and save confusion matrix heatmap.
    """
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title(f"Confusion Matrix: {title}")
    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.tight_layout()
    plt.savefig(os.path.join(folder, "confusion_matrix.png"), dpi=300)
    plt.close()


def plot_roc_curve(y_true, y_score, folder, title):
    """
    Plot and save ROC curve.
    """
    y_true = np.array(y_true)
    y_score = np.array(y_score)
    fpr, tpr, _ = roc_curve(y_true, y_score)
    roc_auc = auc(fpr, tpr)

    plt.figure()
    plt.plot(
        fpr, tpr, color="darkorange", lw=2, label=f"ROC curve (area = {roc_auc:.2f})"
    )
    plt.plot([0, 1], [0, 1], color="navy", lw=2, linestyle="--")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"ROC Curve: {title}")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(os.path.join(folder, "roc_curve.png"), dpi=300)
    plt.close()
