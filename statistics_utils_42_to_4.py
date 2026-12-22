from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, f1_score, hamming_loss, jaccard_score


DETAILED_CATEGORIES = [
    ("F00", "F09", "F00-F09_Organic_mental"),
    ("F10", "F19", "F10-F19_Substance_use"),
    ("F20", "F29", "F20-F29_Schizophrenia"),
    ("F30", "F39", "F30-F39_Mood_disorders"),
    ("F40", "F48", "F40-F48_Neurotic_stress"),
    ("F50", "F59", "F50-F59_Physiological_behavior"),
    ("F60", "F69", "F60-F69_Personality_disorders"),
    ("F70", "F79", "F70-F79_Mental_retardation"),
    ("F80", "F89", "F80-F89_Psychological_development"),
    ("F90", "F98", "F90-F98_Childhood_behavioral"),
    ("F99", "F99", "F99-F99_Unspecified_mental"),
    ("G00", "G09", "G00-G09_CNS_inflammatory"),
    ("G10", "G14", "G10-G14_Systemic_atrophies"),
    ("G20", "G26", "G20-G26_Extrapyramidal"),
    ("G30", "G32", "G30-G32_Other_degenerative"),
    ("G35", "G37", "G35-G37_Demyelinating"),
    ("G40", "G47", "G40-G47_Episodic_paroxysmal"),
    ("G50", "G59", "G50-G59_Nerve_plexus"),
    ("G60", "G64", "G60-G64_Polyneuropathies"),
    ("G70", "G73", "G70-G73_Myoneural_muscle"),
    ("G80", "G83", "G80-G83_Cerebral_palsy"),
    ("G90", "G99", "G90-G99_Other_nervous"),
    ("J00", "J06", "J00-J06_Acute_upper_resp"),
    ("J09", "J18", "J09-J18_Influenza_pneumonia"),
    ("J20", "J22", "J20-J22_Other_acute_lower_resp"),
    ("J30", "J39", "J30-J39_Other_upper_resp"),
    ("J40", "J47", "J40-J47_Chronic_lower_resp"),
    ("J60", "J70", "J60-J70_Lung_external_agents"),
    ("J80", "J84", "J80-J84_Interstitial_lung"),
    ("J85", "J86", "J85-J86_Suppurative_lower_resp"),
    ("J90", "J94", "J90-J94_Pleura_diseases"),
    ("J95", "J99", "J95-J99_Other_respiratory"),
    ("K00", "K14", "K00-K14_Oral_cavity"),
    ("K20", "K31", "K20-K31_Esophagus_stomach"),
    ("K35", "K38", "K35-K38_Appendix"),
    ("K40", "K46", "K40-K46_Hernia"),
    ("K50", "K52", "K50-K52_Noninfective_enteritis"),
    ("K55", "K64", "K55-K64_Intestine_diseases"),
    ("K65", "K67", "K65-K67_Peritoneum"),
    ("K70", "K77", "K70-K77_Liver"),
    ("K80", "K87", "K80-K87_Gallbladder_pancreas"),
    ("K90", "K93", "K90-K93_Other_digestive"),
]

MAJOR_LABELS = ["F", "G", "J", "K"]
DETAILED_LABELS = [label for _, _, label in DETAILED_CATEGORIES]
DETAILED_BY_MAJOR = {
    major: [label for label in DETAILED_LABELS if label.startswith(major)]
    for major in MAJOR_LABELS
}


def _has_any_columns(df, prefix, labels):
    return any(f"{prefix}{label}" in df.columns for label in labels)


def _aggregate_to_major(df, source_prefix):

    use_detailed_schema = _has_any_columns(df, source_prefix, DETAILED_LABELS)
    columns = {}

    for major in MAJOR_LABELS:
        if use_detailed_schema:
            detailed_cols = [
                f"{source_prefix}{label}"
                for label in DETAILED_BY_MAJOR[major]
                if f"{source_prefix}{label}" in df.columns
            ]
            if detailed_cols:
                columns[major] = df[detailed_cols].fillna(0).max(axis=1)
                continue

        direct_col = f"{source_prefix}{major}"
        if direct_col in df.columns:
            columns[major] = df[direct_col].fillna(0)
        else:
            columns[major] = pd.Series(0, index=df.index)

    return pd.DataFrame(columns, index=df.index)[MAJOR_LABELS]


def _resolve_true_matrix(df):
    if not _has_any_columns(df, "true_", DETAILED_LABELS) and not _has_any_columns(df, "true_", MAJOR_LABELS):
        raise ValueError("No true columns found (looking for true_* columns).")
    return _aggregate_to_major(df, "true_")


def _resolve_pred_matrix(df):
    if not _has_any_columns(df, "pred_", DETAILED_LABELS) and not _has_any_columns(df, "pred_", MAJOR_LABELS):
        raise ValueError("No prediction columns found (looking for pred_* columns).")
    return _aggregate_to_major(df, "pred_")


def _resolve_prob_matrix(df):
    if not _has_any_columns(df, "prob_", DETAILED_LABELS) and not _has_any_columns(df, "prob_", MAJOR_LABELS):
        return None
    return _aggregate_to_major(df, "prob_")


def calculate_stats(
    file_path="bow/evaluation_results_bow_42_0418.csv",
    output_file="42-4_stats/eredmenyek_stats_bow_42_to_4.txt",
    threshold=0.35,
):
    print(f"Loading results from {file_path}...")
    try:
        df = pd.read_csv(file_path)
    except FileNotFoundError:
        print(f"Error: {file_path} not found. Please run the prediction script first to generate results.")
        return

    try:
        y_true = _resolve_true_matrix(df).values
    except ValueError as exc:
        print(f"Error: {exc}")
        return

    thresh_str = "Pre-calculated in CSV"

    if threshold is not None:
        print(f"Checking for probability columns to apply threshold {threshold}...")
        prob_matrix = _resolve_prob_matrix(df)

        if prob_matrix is None:
            print("Warning: No probability columns found.")
            print("Falling back to existing 'pred_' columns. Threshold will be ignored.")
            try:
                y_pred = _resolve_pred_matrix(df).values
            except ValueError as exc:
                print(f"Error: {exc}")
                return
            thresh_str = "Ignored (No probability columns found in CSV, used pre-calculated)"
        else:
            print(f"Recalculating predictions with threshold {threshold} on aggregated 4-group probabilities...")
            y_pred = (prob_matrix.values >= threshold).astype(int)
            thresh_str = f"Threshold used: {threshold} (aggregated from 42 detailed probabilities)"
    else:
        try:
            y_pred = _resolve_pred_matrix(df).values
        except ValueError as exc:
            print(f"Error: {exc}")
            return

    print("Calculating statistics for the aggregated F/G/J/K groups...")
    y_true = np.clip(y_true, 0, 1)
    y_pred = np.clip(y_pred, 0, 1)
    target_names = MAJOR_LABELS
    report_str = classification_report(y_true, y_pred, target_names=target_names, zero_division=0)

    acc = accuracy_score(y_true, y_pred)
    hamming = hamming_loss(y_true, y_pred)
    jaccard = jaccard_score(y_true, y_pred, average="samples", zero_division=0)
    f1_micro = f1_score(y_true, y_pred, average="micro", zero_division=0)
    f1_macro = f1_score(y_true, y_pred, average="macro", zero_division=0)

    acc_str = f"Subset Accuracy (Exact Match): {acc:.4f}"
    hamming_str = f"Hamming Loss (Lower is better): {hamming:.4f}"
    jaccard_str = f"Jaccard Score (Samples average): {jaccard:.4f}"
    f1_str = f"F1 Score (Micro): {f1_micro:.4f} | F1 Score (Macro): {f1_macro:.4f}"
    thresh_final_str = f"Threshold status: {thresh_str}"

    print("\n--- Classification Report (Aggregated 42 -> 4) ---")
    print(report_str)
    print("-" * 30)
    print(acc_str)
    print(hamming_str)
    print(jaccard_str)
    print(f1_str)
    print(thresh_final_str)

    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as f:
        f.write("--- Classification Report (Aggregated 42 -> 4) ---\n")
        f.write(report_str)
        f.write("\n" + "-" * 30 + "\n")
        f.write(acc_str + "\n")
        f.write(hamming_str + "\n")
        f.write(jaccard_str + "\n")
        f.write(f1_str + "\n")
        f.write(thresh_final_str + "\n")

    print(f"\nResults saved to {output_file}")


if __name__ == "__main__":
    calculate_stats()

