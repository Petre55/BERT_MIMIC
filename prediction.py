import pandas as pd
import numpy as np
from scipy.special import expit
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer
from datasets import Dataset
import torch

MODEL_PATH = "./final_bert_model_new_42"
CSV_PATH = "test_data.csv"
PREDICTION_THRESHOLD = 0.35

test_df = pd.read_csv(CSV_PATH)
test_df = test_df.sample(1000, random_state=42)
test_df["text"] = test_df["text"].fillna("").astype(str)


target_cols = [
    "F",
    "G",
    "K",
    "J"
]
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

print("Saját modell és tokenizer betöltése...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)

test_dataset = Dataset.from_pandas(test_df)

def tokenize_function(examples):
    return tokenizer(
        examples["text"],
        padding="max_length",
        truncation=True,
        max_length=512
    )

print("Szövegek tokenizálása...")
encoded_test_dataset = test_dataset.map(tokenize_function, batched=True)

trainer = Trainer(model=model)

print("Predikció a teszt adatokon...")
predictions_output = trainer.predict(encoded_test_dataset)
logits = predictions_output.predictions

probs = expit(logits)

y_pred_new = (probs >= PREDICTION_THRESHOLD).astype(int)

results_df = pd.DataFrame(y_pred_new, columns=[f"pred_{c}" for c in target_cols])

results_df["text_snippet"] = test_df["text"].values

for idx, col in enumerate(target_cols):
    results_df[f"true_{col}"] = test_df[col].values
    results_df[f"prob_{col}"] = probs[:, idx]

results_df.to_csv("evaluation_results_bert_42_0418.csv", index=False)
print("Eredmények sikeresen kimentve.")