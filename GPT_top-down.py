import pandas as pd
import numpy as np
import json
from pathlib import Path
from tqdm import tqdm

import ollama

target_cols = ['F', 'G', 'K', 'J']
target_cols_42 = [
    "F00-F09_Organic_mental",
    "F10-F19_Substance_use",
    "F20-F29_Schizophrenia",
    "F30-F39_Mood_disorders",
    "F40-F48_Neurotic_stress",
    "F50-F59_Physiological_behavior",
    "F60-F69_Personality_disorders",
    "F70-F79_Mental_retardation",
    "F80-F89_Psychological_development",
    "F90-F98_Childhood_behavioral",
    "F99-F99_Unspecified_mental",
    "G00-G09_CNS_inflammatory",
    "G10-G14_Systemic_atrophies",
    "G20-G26_Extrapyramidal",
    "G30-G32_Other_degenerative",
    "G35-G37_Demyelinating",
    "G40-G47_Episodic_paroxysmal",
    "G50-G59_Nerve_plexus",
    "G60-G64_Polyneuropathies",
    "G70-G73_Myoneural_muscle",
    "G80-G83_Cerebral_palsy",
    "G90-G99_Other_nervous",
    "J00-J06_Acute_upper_resp",
    "J09-J18_Influenza_pneumonia",
    "J20-J22_Other_acute_lower_resp",
    "J30-J39_Other_upper_resp",
    "J40-J47_Chronic_lower_resp",
    "J60-J70_Lung_external_agents",
    "J80-J84_Interstitial_lung",
    "J85-J86_Suppurative_lower_resp",
    "J90-J94_Pleura_diseases",
    "J95-J99_Other_respiratory",
    "K00-K14_Oral_cavity",
    "K20-K31_Esophagus_stomach",
    "K35-K38_Appendix",
    "K40-K46_Hernia",
    "K50-K52_Noninfective_enteritis",
    "K55-K64_Intestine_diseases",
    "K65-K67_Peritoneum",
    "K70-K77_Liver",
    "K80-K87_Gallbladder_pancreas",
    "K90-K93_Other_digestive"
]

REQUIRED_4_COLS = set(target_cols)
REQUIRED_42_COLS = set(target_cols_42)


def _load_csv_with_columns(candidates, required_cols, description):
    for candidate in candidates:
        path = Path(candidate)
        if not path.exists():
            continue

        header_df = pd.read_csv(path, nrows=0)
        columns = set(header_df.columns)
        if required_cols.issubset(columns):
            return pd.read_csv(path)

    raise FileNotFoundError(
        f"Could not find a {description} CSV. Looked for: {', '.join(str(c) for c in candidates)}"
    )


def _align_4_and_42_frames(df_4, df_42):
    if "hadm_id" in df_4.columns and "hadm_id" in df_42.columns:
        merged = pd.merge(
            df_4.reset_index(drop=True),
            df_42.reset_index(drop=True),
            on="hadm_id",
            how="inner",
            suffixes=("_4", "_42"),
        )
        return merged, "hadm_id"

    if "text" in df_4.columns and "text" in df_42.columns:
        if len(df_4) == len(df_42) and df_4["text"].reset_index(drop=True).equals(df_42["text"].reset_index(drop=True)):
            return pd.concat(
                [df_4.reset_index(drop=True).add_suffix("_4"), df_42.reset_index(drop=True).add_suffix("_42")],
                axis=1,
            ), "row_order"

        merged = pd.merge(
            df_4.reset_index(drop=True),
            df_42.reset_index(drop=True),
            on="text",
            how="inner",
            suffixes=("_4", "_42"),
        )
        return merged, "text"

    if len(df_4) != len(df_42):
        raise ValueError(
            f"Cannot align dataframes safely: row counts differ ({len(df_4)} vs {len(df_42)}) and no shared key was found."
        )

    return pd.concat(
        [df_4.reset_index(drop=True).add_suffix("_4"), df_42.reset_index(drop=True).add_suffix("_42")],
        axis=1,
    ), "row_order"


def _normalize_json_prediction(parsed_result, labels):
    if not isinstance(parsed_result, dict):
        return [0] * len(labels)

    normalized = []
    for label in labels:
        value = parsed_result.get(label, 0)
        try:
            normalized.append(1 if int(value) == 1 else 0)
        except (TypeError, ValueError):
            normalized.append(0)
    return normalized
print("Adatok betöltése...")
test_df_4 = _load_csv_with_columns(
    candidates=["test_data_4.csv", "test_data.csv"],
    required_cols=REQUIRED_4_COLS,
    description="4-category",
)
test_df_42 = _load_csv_with_columns(
    candidates=["test_data.csv", "test_data_42.csv", "test_data_42_labels.csv"],
    required_cols=REQUIRED_42_COLS,
    description="42-category",
)

aligned_df, alignment_mode = _align_4_and_42_frames(test_df_4, test_df_42)
aligned_df = aligned_df.sample(min(1000, len(aligned_df)), random_state=42).reset_index(drop=True)

print("\nAdatok eloszlása (Multi-label):")
if alignment_mode == "hadm_id":
    print(aligned_df[[f"{col}_4" if f"{col}_4" in aligned_df.columns else col for col in target_cols]].sum())
else:
    print("Aligned samples:", len(aligned_df))

OLLAMA_MODEL = "llama3"

def predict_with_ollama(text_input):
    system_prompt = """
    Given the following discharge summary, predict whether the patient has any diagnoses in the following ICD-10 categories:
    F: Mental, Behavioral and Neurodevelopmental disorders
    G: Diseases of the nervous system
    K: Diseases of the digestive system
    J: Diseases of the respiratory system

    Respond ONLY with a JSON object where keys are the categories ('F', 'G', 'K', 'J') and values are 1 if the diagnosis is present and 0 otherwise.
    Example: {"F": 1, "G": 0, "K": 1, "J": 0}
    """
    try:
        # Hívás a lokális Ollama szerver felé
        response = ollama.chat(
            model=OLLAMA_MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Discharge summary:\n{text_input}"}
            ],
            format='json',
            options={
                "temperature": 0.0
            }
        )

        # A válasz kinyerése
        result = response['message']['content']
        parsed_result = json.loads(result)

        return _normalize_json_prediction(parsed_result, target_cols)
    except Exception as e:
        print(f"Hiba a predikció során: {e}")
        return [0] * len(target_cols)
def predict_42(text_input,F,G,K,J):
    system_prompt_main = """
       Given the following discharge summary, predict whether the patient has any diagnoses in the following specific ICD-10 sub-categories:

       Respond ONLY with a valid JSON object where keys are the exact sub-category strings listed below, and values are 1 if a corresponding diagnosis is present in the summary and 0 otherwise. Include all keys in your response.

       Example: 
       {
         "F00-F09_Organic_mental": 0, 
         "F10-F19_Substance_use": 1, 
         "F20-F29_Schizophrenia": 0,
         "G00-G09_CNS_inflammatory": 0,
         "J09-J18_Influenza_pneumonia": 1,
         "K70-K77_Liver": 0
         ... [include all keys]
       }
       """
    system_prompt_F = """
        Mental, Behavioral and Neurodevelopmental disorders:
       - F00-F09_Organic_mental
       - F10-F19_Substance_use
       - F20-F29_Schizophrenia
       - F30-F39_Mood_disorders
       - F40-F48_Neurotic_stress
       - F50-F59_Physiological_behavior
       - F60-F69_Personality_disorders
       - F70-F79_Mental_retardation
       - F80-F89_Psychological_development
       - F90-F98_Childhood_behavioral
       - F99-F99_Unspecified_mental
       """
    system_prompt_G = """
        Diseases of the nervous system:
       - G00-G09_CNS_inflammatory
       - G10-G14_Systemic_atrophies
       - G20-G26_Extrapyramidal
       - G30-G32_Other_degenerative
       - G35-G37_Demyelinating
       - G40-G47_Episodic_paroxysmal
       - G50-G59_Nerve_plexus
       - G60-G64_Polyneuropathies
       - G70-G73_Myoneural_muscle
       - G80-G83_Cerebral_palsy
       - G90-G99_Other_nervous
       """
    system_prompt_J = """
        Diseases of the respiratory system:
       - J00-J06_Acute_upper_resp
       - J09-J18_Influenza_pneumonia
       - J20-J22_Other_acute_lower_resp
       - J30-J39_Other_upper_resp
       - J40-J47_Chronic_lower_resp
       - J60-J70_Lung_external_agents
       - J80-J84_Interstitial_lung
       - J85-J86_Suppurative_lower_resp
       - J90-J94_Pleura_diseases
       - J95-J99_Other_respiratory
       """
    system_prompt_K = """
       Diseases of the digestive system:
       - K00-K14_Oral_cavity
       - K20-K31_Esophagus_stomach
       - K35-K38_Appendix
       - K40-K46_Hernia
       - K50-K52_Noninfective_enteritis
       - K55-K64_Intestine_diseases
       - K65-K67_Peritoneum
       - K70-K77_Liver
       - K80-K87_Gallbladder_pancreas
       - K90-K93_Other_digestive
       """
    for enabled, prompt in ((J, system_prompt_J), (K, system_prompt_K), (G, system_prompt_G), (F, system_prompt_F)):
        if enabled:
            system_prompt_main += "\n" + prompt
    try:
        response = ollama.chat(
            model=OLLAMA_MODEL,
            messages=[
                {"role": "system", "content": system_prompt_main},
                {"role": "user", "content": f"Discharge summary:\n{text_input}"}
            ],
            format='json',
            options={
                "temperature": 0.0
            }
        )

        result = response['message']['content']
        parsed_result = json.loads(result)

        return _normalize_json_prediction(parsed_result, target_cols_42)
    except Exception as e:
        print(f"Hiba a predikció során: {e}")
        return [0] * len(target_cols_42)


print(f"Predikció a teszt adatokon a lokális {OLLAMA_MODEL} modellel...")

major_predictions = []
detail_predictions = []

text_column = "text_4" if "text_4" in aligned_df.columns else "text"

for _, row in tqdm(aligned_df.iterrows(), total=len(aligned_df), desc="Processing texts"):
    text = row[text_column]
    major_preds = predict_with_ollama(text)
    detail_preds = predict_42(text, major_preds[0], major_preds[1], major_preds[2], major_preds[3])
    major_predictions.append(major_preds)
    detail_predictions.append(detail_preds)

major_predictions_np = np.array(major_predictions)
detail_predictions_np = np.array(detail_predictions)

results_df = pd.DataFrame(major_predictions_np, columns=[f"pred_{c}" for c in target_cols])
detail_results_df = pd.DataFrame(detail_predictions_np, columns=[f"pred_{c}" for c in target_cols_42])

results_df = pd.concat([results_df, detail_results_df], axis=1)
results_df["text_snippet"] = aligned_df[text_column].values
for idx, col in enumerate(target_cols):
    true_col_4 = f"{col}_4" if f"{col}_4" in aligned_df.columns else col
    results_df[f"true_{col}"] = aligned_df[true_col_4].values

for col in target_cols_42:
    true_col_42 = f"{col}_42" if f"{col}_42" in aligned_df.columns else col
    if true_col_42 in aligned_df.columns:
        results_df[f"true_{col}"] = aligned_df[true_col_42].values

results_df.to_csv("evaluation_results_ollama_top_down.csv", index=False)
print("Eredmények mentve: evaluation_results_ollama_42.csv")
