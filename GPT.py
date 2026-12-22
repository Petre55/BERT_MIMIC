import pandas as pd
import numpy as np
import json
from tqdm import tqdm

import ollama

target_cols = ['F', 'G', 'K', 'J']
target_cols = [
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
print("Adatok betöltése...")
test_df = pd.read_csv("test_data.csv")
test_df = test_df.sample(1000, random_state=42)

print("\nAdatok eloszlása (Multi-label):")
print(test_df[target_cols].sum())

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
    system_prompt = """
    Given the following discharge summary, predict whether the patient has any diagnoses in the following specific ICD-10 sub-categories:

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

    Respond ONLY with a valid JSON object where keys are the exact sub-category strings listed above, and values are 1 if a corresponding diagnosis is present in the summary and 0 otherwise. Include all keys in your response.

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


    try:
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

        return [parsed_result.get(col, 0) for col in target_cols]
    except Exception as e:
        print(f"Hiba a predikció során: {e}")
        return [0] * len(target_cols)  # Hiba esetén alapértelmezett értékek


print(f"Predikció a teszt adatokon a lokális {OLLAMA_MODEL} modellel...")

predictions = []

for text in tqdm(test_df["text"], desc="Processing texts"):
    preds = predict_with_ollama(text)
    predictions.append(preds)
predictions_np = np.array(predictions)
results_df = pd.DataFrame(predictions_np, columns=[f"pred_{c}" for c in target_cols])
results_df["text_snippet"] = test_df["text"].values
for idx, col in enumerate(target_cols):
    results_df[f"true_{col}"] = test_df[col].values

results_df.to_csv("evaluation_results_ollama_42.csv", index=False)
print("Eredmények mentve: evaluation_results_ollama_42.csv")
