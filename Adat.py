import pandas as pd
from sklearn.model_selection import train_test_split

#DETAILED_CATEGORIES =[
#    ("F00","F99","F"),
#    ("G00", "G99", "G"),
#    ("K00", "K99", "K"),
#    ("J00", "J99", "J"),
#
#]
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

target_cols = [cat[2] for cat in DETAILED_CATEGORIES]

print("Adatok betöltése...")
diag = pd.read_csv("mimic-iv-3.1/hosp/diagnoses_icd.csv.gz")
notes = pd.read_csv("note/discharge.csv.gz")
diag = diag[diag["icd_version"] == 10].copy()


def get_detailed_icd_category(code):
    code = str(code).strip().upper()
    if len(code) < 3: return None
    prefix = code[:3]

    for start, end, label in DETAILED_CATEGORIES:
        if start <= prefix <= end:
            return label
    return None


print("Diagnózisok részletes kategorizálása...")
diag["temp_cat"] = diag["icd_code"].apply(get_detailed_icd_category)

diag_filtered = diag.dropna(subset=["temp_cat"]).copy()

print("One-hot encoding készítése...")
admission_dummies = pd.get_dummies(diag_filtered["temp_cat"])
admission_dummies["hadm_id"] = diag_filtered["hadm_id"]

admission_flags = admission_dummies.groupby("hadm_id").max().reset_index()

for col in target_cols:
    if col not in admission_flags.columns:
        admission_flags[col] = 0

admission_flags = admission_flags[["hadm_id"] + target_cols]
admission_flags[target_cols] = admission_flags[target_cols].astype(int)

clean_flags = admission_flags.copy()


print(f"Betegek száma, akiknek van legalább 1 releváns diagnózisa: {len(clean_flags)}")

merged = pd.merge(clean_flags, notes, on="hadm_id", how="inner")

df = merged.dropna(subset=["text"])
df["text"] = df["text"].astype(str).str.strip()
df = df[df["text"].str.len() > 50].reset_index(drop=True)

print("\nAdatok eloszlása (Multi-label):")
print(df[target_cols].sum())

def smart_truncate(text, max_chars=3000):
    if len(text) <= max_chars:
        return text
    cut = max_chars // 2
    return text[:cut] + " ... " + text[-cut:]

print("Szöveg optimalizálása (eleje + vége megtartása)...")
df["text"] = df["text"].apply(smart_truncate)

train_val_df, test_df = train_test_split(
    df,
    test_size=0.2,
    random_state=42
)
train_df,val_df=train_test_split(
	train_val_df,
	test_size=0.2,
	random_state=42
)

# REMOVED THE TRAIN_LIMIT BLOCK TO USE ALL DATA
print(f"Teljes train méret: {len(train_df)}")
print(f"Teljes test méret: {len(test_df)}")
print(f"Teljes val méret: {len(val_df)}")

print("Adatok mentése CSV formátumba...")
train_df.to_csv("train_data_42.csv", index=False)
val_df.to_csv("val_data_42.csv", index=False)
test_df.to_csv("test_data_42.csv", index=False)
print("Mentés sikeres!")
