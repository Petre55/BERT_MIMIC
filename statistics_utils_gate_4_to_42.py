from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, f1_score, hamming_loss, jaccard_score


MAJOR_LABELS = ["F", "G", "J", "K"]
ALIGNMENT_KEY_CANDIDATES = ["hadm_id", "text_snippet"]


def _align_frames(df_4, df_42, align_on=None):
    if align_on:
        if align_on not in df_4.columns or align_on not in df_42.columns:
            raise ValueError(f"Alignment key '{align_on}' is missing from one of the files.")
        merged = df_42.merge(df_4, on=align_on, how="inner", suffixes=("_42", "_4"))
        if merged.empty:
            raise ValueError(f"No matching rows found using align_on='{align_on}'.")
        return merged

    if len(df_4) == len(df_42):
        return pd.concat([df_42.reset_index(drop=True), df_4.reset_index(drop=True)], axis=1)

    for key in ALIGNMENT_KEY_CANDIDATES:
        if key in df_4.columns and key in df_42.columns:
            if df_4[key].is_unique and df_42[key].is_unique:
                merged = df_42.merge(df_4, on=key, how="inner", suffixes=("_42", "_4"))
                if not merged.empty:
                    print(f"Lengths differ; aligned rows using key '{key}'.")
                    return merged

    raise ValueError(
        "Could not align files automatically. Provide align_on with a shared unique key "
        "or use files with matching row counts/order."
    )


def _resolve_major_pred_from_4(df, threshold_4=None):
    major_preds = {}
    source = "pre-calculated pred_* in 4-category file"

    has_all_prob = all(f"prob_{m}" in df.columns for m in MAJOR_LABELS)
    has_all_pred = all(f"pred_{m}" in df.columns for m in MAJOR_LABELS)

    if threshold_4 is not None and has_all_prob:
        for major in MAJOR_LABELS:
            major_preds[major] = (df[f"prob_{major}"].fillna(0).values >= threshold_4).astype(int)
        source = f"thresholded prob_* in 4-category file (threshold={threshold_4})"
    elif has_all_pred:
        for major in MAJOR_LABELS:
            major_preds[major] = np.clip(df[f"pred_{major}"].fillna(0).values, 0, 1).astype(int)
        if threshold_4 is not None and not has_all_prob:
            source = "pre-calculated pred_* in 4-category file (threshold ignored: prob_* missing)"
    else:
        missing = [m for m in MAJOR_LABELS if f"pred_{m}" not in df.columns and f"prob_{m}" not in df.columns]
        raise ValueError(f"4-category file is missing columns for major labels: {missing}")

    return pd.DataFrame(major_preds), source


def _resolve_detailed_labels(df_42):
    true_cols = [c for c in df_42.columns if c.startswith("true_")]
    if not true_cols:
        raise ValueError("No true_* columns found in 42-category file.")

    labels = [c.replace("true_", "") for c in true_cols]
    return labels


def _resolve_pred_from_42(df_42, detailed_labels, threshold_42=None):
    pred_cols = [f"pred_{label}" for label in detailed_labels]
    missing_pred = [c for c in pred_cols if c not in df_42.columns]

    if threshold_42 is not None:
        prob_cols = [f"prob_{label}" for label in detailed_labels]
        missing_prob = [c for c in prob_cols if c not in df_42.columns]
        if not missing_prob:
            preds = (df_42[prob_cols].fillna(0).values >= threshold_42).astype(int)
            source = f"thresholded prob_* in 42-category file (threshold={threshold_42})"
            return preds, source

    if missing_pred:
        raise ValueError(f"42-category file is missing prediction columns: {missing_pred[:5]}")

    preds = np.clip(df_42[pred_cols].fillna(0).values, 0, 1).astype(int)
    if threshold_42 is not None:
        source = "pre-calculated pred_* in 42-category file (threshold ignored: prob_* missing)"
    else:
        source = "pre-calculated pred_* in 42-category file"
    return preds, source


def calculate_stats_with_major_gating(
    file_path_4="evaluation_results_ollama_4.csv",
    file_path_42="evaluation_results_ollama_42.csv",
    output_file="42-4_stats/eredmenyek_stats_ollama_gated_42_by_4.txt",
    gated_predictions_csv="42-4_stats/evaluation_results_42_gated_by_4.csv",
    threshold_4=0.35,
    threshold_42=0.35,
    align_on=None,
):
    print(f"Loading 4-category results from {file_path_4}...")
    print(f"Loading 42-category results from {file_path_42}...")

    try:
        df_4 = cast(pd.DataFrame, pd.read_csv(file_path_4))
        df_42 = cast(pd.DataFrame, pd.read_csv(file_path_42))
    except FileNotFoundError as exc:
        print(f"Error: {exc}")
        return

    try:
        merged = _align_frames(df_4, df_42, align_on=align_on)
        detailed_labels = _resolve_detailed_labels(merged)
        major_pred_df, source_4 = _resolve_major_pred_from_4(merged, threshold_4=threshold_4)
        y_pred_42, source_42 = _resolve_pred_from_42(merged, detailed_labels, threshold_42=threshold_42)
    except ValueError as exc:
        print(f"Error: {exc}")
        return

    y_true = merged[[f"true_{label}" for label in detailed_labels]].fillna(0).values.astype(int)

    label_to_idx = {label: idx for idx, label in enumerate(detailed_labels)}
    gating_changes = {major: 0 for major in MAJOR_LABELS}

    # Apply major-gating: if major prediction is 0 in 4-category file, force all 42 sublabels in that major to 0.
    for major in MAJOR_LABELS:
        major_indices = [idx for label, idx in label_to_idx.items() if label.startswith(major)]
        if not major_indices:
            continue

        gate_is_zero = major_pred_df[major].values == 0
        if not np.any(gate_is_zero):
            continue

        before = y_pred_42[:, major_indices].copy()
        y_pred_42[np.ix_(gate_is_zero, major_indices)] = 0
        gating_changes[major] = int(np.sum(before[np.ix_(gate_is_zero, range(len(major_indices)))]))

    y_true = np.clip(y_true, 0, 1)
    y_pred = np.clip(y_pred_42, 0, 1)

    report_str = str(classification_report(y_true, y_pred, target_names=detailed_labels, zero_division=0))
    acc = accuracy_score(y_true, y_pred)
    hamming = hamming_loss(y_true, y_pred)
    jaccard = jaccard_score(y_true, y_pred, average="samples", zero_division=0)
    f1_micro = f1_score(y_true, y_pred, average="micro", zero_division=0)
    f1_macro = f1_score(y_true, y_pred, average="macro", zero_division=0)

    acc_str = f"Subset Accuracy (Exact Match): {acc:.4f}"
    hamming_str = f"Hamming Loss (Lower is better): {hamming:.4f}"
    jaccard_str = f"Jaccard Score (Samples average): {jaccard:.4f}"
    f1_str = f"F1 Score (Micro): {f1_micro:.4f} | F1 Score (Macro): {f1_macro:.4f}"
    source_4_str = f"4-category source: {source_4}"
    source_42_str = f"42-category source: {source_42}"
    gating_str = (
        "Gating changes (number of 1->0 forced detailed predictions): "
        + ", ".join([f"{major}={count}" for major, count in gating_changes.items()])
    )

    print("\n--- Classification Report (42 labels, gated by 4-label predictions) ---")
    print(report_str)
    print("-" * 30)
    print(acc_str)
    print(hamming_str)
    print(jaccard_str)
    print(f1_str)
    print(source_4_str)
    print(source_42_str)
    print(gating_str)

    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as f:
        f.write("--- Classification Report (42 labels, gated by 4-label predictions) ---\n")
        f.write(report_str)
        f.write("\n" + "-" * 30 + "\n")
        f.write(acc_str + "\n")
        f.write(hamming_str + "\n")
        f.write(jaccard_str + "\n")
        f.write(f1_str + "\n")
        f.write(source_4_str + "\n")
        f.write(source_42_str + "\n")
        f.write(gating_str + "\n")

    gated_df = merged.copy()
    for idx, label in enumerate(detailed_labels):
        gated_df[f"pred_{label}"] = y_pred[:, idx]

    gated_csv_path = Path(gated_predictions_csv)
    gated_csv_path.parent.mkdir(parents=True, exist_ok=True)
    gated_df.to_csv(gated_csv_path, index=False)

    print(f"\nResults saved to {output_file}")
    print(f"Gated predictions saved to {gated_predictions_csv}")


if __name__ == "__main__":
    calculate_stats_with_major_gating()

