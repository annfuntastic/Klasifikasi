import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    confusion_matrix,
    classification_report
)

def plot_training_history(history_df, result_dir, model_name):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    # Subplot 1: Train Loss vs Val Loss
    axes[0].plot(history_df["epoch"], history_df["train_loss"], marker="o", label="Train Loss", color="royalblue")
    axes[0].plot(history_df["epoch"], history_df["val_loss"], marker="s", label="Validation Loss", color="crimson")
    axes[0].set_title(f"Training & Validation Loss - {model_name}")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(True, linestyle="--", alpha=0.6)

    # Subplot 2: Train Accuracy vs Val Accuracy
    axes[1].plot(history_df["epoch"], history_df["train_acc"], marker="o", label="Train Accuracy", color="royalblue")
    axes[1].plot(history_df["epoch"], history_df["val_acc"], marker="s", label="Validation Accuracy", color="seagreen")
    axes[1].set_title(f"Training & Validation Accuracy - {model_name}")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()
    axes[1].grid(True, linestyle="--", alpha=0.6)

    plt.tight_layout()
    plt.savefig(os.path.join(result_dir, "loss_accuracy_curve.png"), dpi=300)
    plt.close()

def evaluate_and_save(y_true, y_probs, test_loss, best_thresh, result_dir, model_name, gpu_name, cmap="Blues", line_color="darkorange"):
    os.makedirs(result_dir, exist_ok=True)
    y_pred = (y_probs >= best_thresh).astype(int)

    acc = float(accuracy_score(y_true, y_pred))
    prec_pos = float(precision_score(y_true, y_pred, pos_label=1, zero_division=0))
    rec_pos = float(recall_score(y_true, y_pred, pos_label=1, zero_division=0))
    f1_pos = float(f1_score(y_true, y_pred, pos_label=1, zero_division=0))
    f1_macro = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    roc_auc = float(roc_auc_score(y_true, y_probs))
    cm = confusion_matrix(y_true, y_pred)

    print(f"\n=== HASIL EVALUASI TEST SET {model_name.upper()} (Threshold = {best_thresh:.2f}) ===")
    print(f"Test Loss           : {test_loss:.4f}")
    print(f"Accuracy            : {acc:.4f}")
    print(f"Precision (Kelas 1) : {prec_pos:.4f}")
    print(f"Recall (Kelas 1)    : {rec_pos:.4f}")
    print(f"F1-Score (Kelas 1)  : {f1_pos:.4f}")
    print(f"F1-Score (Macro)    : {f1_macro:.4f}")
    print(f"AUC-ROC             : {roc_auc:.4f}")
    print("\nDetail Classification Report:")
    print(classification_report(y_true, y_pred, digits=4, zero_division=0))

    metrics_data = {
        "model": model_name,
        "gpu": gpu_name,
        "best_threshold": best_thresh,
        "summary_metrics": {
            "test_loss": float(test_loss),
            "accuracy": acc,
            "precision_class_1": prec_pos,
            "recall_class_1": rec_pos,
            "f1_score_class_1": f1_pos,
            "f1_score_macro": f1_macro,
            "auc_roc": roc_auc
        },
        "confusion_matrix": cm.tolist(),
        "classification_report": classification_report(y_true, y_pred, output_dict=True, zero_division=0)
    }
    with open(os.path.join(result_dir, "metrics_report.json"), "w") as f:
        json.dump(metrics_data, f, indent=4)

    # Confusion Matrix
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap=cmap, xticklabels=["Normal (0)", "Promosi Judi (1)"], yticklabels=["Normal (0)", "Promosi Judi (1)"])
    plt.title(f"Confusion Matrix - {model_name}")
    plt.ylabel("Label Aktual")
    plt.xlabel("Label Prediksi")
    plt.tight_layout()
    plt.savefig(os.path.join(result_dir, "confusion_matrix.png"), dpi=300)
    plt.close()

    # ROC Curve
    fpr, tpr, _ = roc_curve(y_true, y_probs)
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, color=line_color, lw=2, label=f"AUC-ROC = {roc_auc:.4f}")
    plt.plot([0, 1], [0, 1], color="navy", lw=1.5, linestyle="--", label="Random Guess (0.5000)")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate (1 - Specificity)")
    plt.ylabel("True Positive Rate (Recall)")
    plt.title(f"ROC Curve - {model_name}")
    plt.legend(loc="lower right")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()
    plt.savefig(os.path.join(result_dir, "roc_curve.png"), dpi=300)
    plt.close()

    # Simpan Prediksi Detail
    test_df = pd.read_csv(os.path.join("data", "test.csv"))
    test_df["prob_class_1"] = y_probs
    test_df["pred_label"] = y_pred
    test_df.to_csv(os.path.join(result_dir, "test_predictions.csv"), index=False)

    print(f"Seluruh hasil & grafik tersimpan di: {result_dir}/")