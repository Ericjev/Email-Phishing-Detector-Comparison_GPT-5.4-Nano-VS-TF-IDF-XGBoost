import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# ==========================================
# LOAD RESULTS
# ==========================================

df = pd.read_csv("results/llm_results.csv")

# ==========================================
# CLEAN PREDICTIONS
# ==========================================

df["llm_prediction"] = (
    df["llm_prediction"]
    .astype(str)
    .str.strip()
    .str.lower()
)

# ==========================================
# GROUND TRUTH
# (already 0 and 1)
# ==========================================

y_true = df["label"].astype(int)

# ==========================================
# CONVERT PREDICTIONS TO 0/1
# ==========================================

label_map = {
    "phishing": 1,
    "legitimate": 0
}

y_pred = df["llm_prediction"].map(label_map)

# ==========================================
# CHECK FOR INVALID PREDICTIONS
# ==========================================

invalid_rows = y_pred.isna()

if invalid_rows.sum() > 0:

    print("\nWARNING: Invalid predictions found:")
    print(df.loc[invalid_rows, "llm_prediction"].unique())

    # Remove invalid rows
    df = df.loc[~invalid_rows]

    y_true = df["label"].astype(int)

    y_pred = df["llm_prediction"].map(label_map)

# ==========================================
# METRICS
# ==========================================

print("\n===================================")
print("MODEL PERFORMANCE")
print("===================================")

print(f"Accuracy : {accuracy_score(y_true, y_pred):.4f}")
print(f"Precision: {precision_score(y_true, y_pred):.4f}")
print(f"Recall   : {recall_score(y_true, y_pred):.4f}")
print(f"F1-Score : {f1_score(y_true, y_pred):.4f}")

# ==========================================
# DATASET DISTRIBUTION
# ==========================================

print("\n===================================")
print("GROUND TRUTH DISTRIBUTION")
print("===================================")

print(df["label"].value_counts())

# ==========================================
# PREDICTION DISTRIBUTION
# ==========================================

print("\n===================================")
print("PREDICTION DISTRIBUTION")
print("===================================")

print(df["llm_prediction"].value_counts())

# ==========================================
# PREDICTION PERCENTAGES
# ==========================================

print("\n===================================")
print("PREDICTION PERCENTAGES")
print("===================================")

print(
    (df["llm_prediction"]
     .value_counts(normalize=True)
     .mul(100)
     .round(2))
)

# ==========================================
# CONFUSION MATRIX
# ==========================================

cm = confusion_matrix(y_true, y_pred)

print("\n===================================")
print("CONFUSION MATRIX")
print("===================================")

print(cm)

print("\nInterpretation:")
print(f"TN (Legitimate -> Legitimate): {cm[0][0]}")
print(f"FP (Legitimate -> Phishing)  : {cm[0][1]}")
print(f"FN (Phishing -> Legitimate)  : {cm[1][0]}")
print(f"TP (Phishing -> Phishing)    : {cm[1][1]}")