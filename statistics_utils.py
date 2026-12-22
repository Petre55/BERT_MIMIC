import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, hamming_loss, jaccard_score, f1_score
import numpy as np


def calculate_stats(file_path="Régi/evaluation_results_bert_new_42.csv", output_file="eredmenyek_stats_bert_42_35.txt",
                    threshold=0.35):
    print(f"Loading results from {file_path}...")
    try:
        df = pd.read_csv(file_path)
    except FileNotFoundError:
        print(f"Error: {file_path} not found. Please run Szakdoga.py first to generate results.")
        return

    true_cols = [c for c in df.columns if c.startswith("true_")]
    target_names = [c.replace("true_", "") for c in true_cols]

    if not target_names:
        print("Error: No target columns found (looking for columns starting with 'true_').")
        return

    y_true = df[true_cols].values

    thresh_str = "Pre-calculated in CSV"

    if threshold is not None:
        print(f"Checking for probability columns to apply threshold {threshold}...")
        prob_cols = [f"prob_{c}" for c in target_names]
        missing_probs = [c for c in prob_cols if c not in df.columns]

        if missing_probs:
            print(f"Warning: Missing probability columns (e.g. {missing_probs[0]}).")
            print("Falling back to existing 'pred_' columns. Threshold will be ignored.")

            # Fallback
            pred_cols = [f"pred_{c}" for c in target_names]
            missing_pred = [c for c in pred_cols if c not in df.columns]
            if missing_pred:
                print(f"Error: Missing prediction columns: {missing_pred}")
                return
            y_pred = df[pred_cols].values
            thresh_str = "Ignored (No probability columns found in CSV, used pre-calculated)"
        else:
            print(f"Recalculating predictions with threshold {threshold}...")
            probs = df[prob_cols].values
            y_pred = (probs >= threshold).astype(int)
            thresh_str = f"Threshold used: {threshold}"
    else:
        pred_cols = [f"pred_{c}" for c in target_names]
        missing_pred = [c for c in pred_cols if c not in df.columns]
        if missing_pred:
            print(f"Error: Missing prediction columns: {missing_pred}")
            return
        y_pred = df[pred_cols].values

    print("Calculating statistics...")
    y_true = np.clip(y_true, 0, 1)
    y_pred = np.clip(y_pred, 0, 1)
    report_str = classification_report(y_true, y_pred, target_names=target_names, zero_division=0)

    # Metrics
    acc = accuracy_score(y_true, y_pred)  # Exact Match
    hamming = hamming_loss(y_true, y_pred)
    jaccard = jaccard_score(y_true, y_pred, average='samples', zero_division=0)

    acc_str = f"Subset Accuracy (Exact Match): {acc:.4f}"
    hamming_str = f"Hamming Loss (Lower is better): {hamming:.4f}"
    jaccard_str = f"Jaccard Score (Samples average): {jaccard:.4f}"
    thresh_final_str = f"Threshold status: {thresh_str}"

    print("\n--- Classification Report ---")
    print(report_str)
    print("-" * 30)
    print(acc_str)
    print(hamming_str)
    print(jaccard_str)
    print(thresh_final_str)

    with open(output_file, "w", encoding="utf-8") as f:
        f.write("--- Classification Report ---\n")
        f.write(report_str)
        f.write("\n" + "-" * 30 + "\n")
        f.write(acc_str + "\n")
        f.write(hamming_str + "\n")
        f.write(jaccard_str + "\n")
        f.write(thresh_final_str + "\n")

    print(f"\nResults saved to {output_file}")


if __name__ == "__main__":
    calculate_stats()