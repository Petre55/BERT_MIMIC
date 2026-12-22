import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.metrics import classification_report, f1_score, accuracy_score
import os

PREDICTION_THRESHOLD = 0.35

# ==========================================
# 1. Adatok betöltése és mintavételezés
# ==========================================
print("Adatok betöltése...")
train_df = pd.read_csv("train_data_4.csv")
test_df = pd.read_csv("test_data_4.csv")

# PONTOSAN ugyanaz az 1000 soros minta, mint a BERT esetében
test_df = test_df.sample(1000, random_state=42)

# ==========================================
# 2. Céloszlopok (42 alkategória)
# ==========================================
target_cols = [
    "F","J","K","G"
]

X_train_raw = train_df["text"].fillna("").astype(str)
X_test_raw = test_df["text"].fillna("").astype(str)

y_train = train_df[target_cols]
y_test = test_df[target_cols]

# ==========================================
# 3. Vektorizálás (Bag of Words)
# ==========================================
print("Vektorizálás (Bag of Words)...")
vectorizer = CountVectorizer(max_features=5000, stop_words='english')
X_train = vectorizer.fit_transform(X_train_raw)
X_test = vectorizer.transform(X_test_raw)

# ==========================================
# 4. Modell tanítása (Logistic Regression)
# ==========================================
print("Modell tanítása (Logistic Regression - OneVsRest)...")
clf = OneVsRestClassifier(LogisticRegression(max_iter=1000, solver='liblinear'))
clf.fit(X_train, y_train)

# ==========================================
# 5. Predikció és kiértékelés
# ==========================================
print("Kiértékelés a teszt adatokon...")
probs = clf.predict_proba(X_test)

# Predikciók a 0.35-ös thresholddal
y_pred_new = (probs >= PREDICTION_THRESHOLD).astype(int)

print("\n--- Classification Report (Bag of Words + Logistic Regression) ---")
print(classification_report(y_test, y_pred_new, target_names=target_cols, zero_division=0))

f1_micro = f1_score(y_test, y_pred_new, average='micro')
acc = accuracy_score(y_test, y_pred_new)

print(f"F1 Score (Micro): {f1_micro:.4f}")
print(f"Subset Accuracy (Exact Match): {acc:.4f}")

# ==========================================
# 6. Eredmények mentése CSV-be
# ==========================================
results_df = pd.DataFrame(y_pred_new, columns=[f"pred_{c}" for c in target_cols])
results_df["text_snippet"] = test_df["text"].values

for idx, col in enumerate(target_cols):
    results_df[f"true_{col}"] = test_df[col].values
    results_df[f"prob_{col}"] = probs[:, idx]

os.makedirs("bow", exist_ok=True)
# Az eredményfájl neve tükrözi a 42 kategóriát
results_df.to_csv("bow/evaluation_results_bow_4_0418.csv", index=False)
print("\nEredmények sikeresen kimentve: bow/evaluation_results_bow_4_0418.csv")