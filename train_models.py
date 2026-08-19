# train_models.py
# Optimized for large datasets (6M+ rows)
# POJK 11/2022: Pasal 5 & 6 - Sistem deteksi insiden siber

# ==========================================================
# IMPORT LIBRARY
# ==========================================================

import os
import time
import warnings
import joblib

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    average_precision_score,
    roc_curve,
    ConfusionMatrixDisplay
)

from imblearn.over_sampling import SMOTE

import xgboost as xgb

# ==========================================================
# MEMBUAT FOLDER OUTPUT
# ==========================================================

os.makedirs('models', exist_ok=True)
os.makedirs('reports', exist_ok=True)

# ==========================================================
# STEP 1 - LOAD DATASET
# ==========================================================

print("=" * 60)
print("STEP 1 - Loading Dataset")
print("=" * 60)

t0 = time.time()

DTYPE_MAP = {
    "step": "int32",
    "amount": "float32",
    "oldbalanceOrg": "float32",
    "newbalanceOrig": "float32",
    "oldbalanceDest": "float32",
    "newbalanceDest": "float32",
    "isFraud": "int8",
    "isFlaggedFraud": "int8",
}

df = pd.read_csv(
    "dataset/dataset.csv",
    dtype=DTYPE_MAP,
    low_memory=False
)

print(f"\nDataset berhasil dimuat dalam {time.time()-t0:.2f} detik")

print("\nUkuran Dataset")
print(df.shape)

print("\nInfo Dataset")
df.info()

print("\n5 Data Pertama")
print(df.head())

print("\nMissing Value")
print(df.isnull().sum())

print("\nStatistik Deskriptif")
print(df.describe().T)

print(f"\nRAM Usage : {df.memory_usage(deep=True).sum()/1e6:.2f} MB")

# ==========================================================
# STEP 2 - FEATURE ENGINEERING
# ==========================================================

print("\n" + "=" * 60)
print("STEP 2 - Feature Engineering")
print("=" * 60)

df = df.drop(
    ["nameOrig","nameDest","isFlaggedFraud"],
    axis=1
)

df["orig_balance_diff"] = (
    df["oldbalanceOrg"]
    - df["newbalanceOrig"]
    - df["amount"]
).abs().astype("float32")

df["dest_balance_diff"] = (
    df["newbalanceDest"]
    - df["oldbalanceDest"]
    - df["amount"]
).abs().astype("float32")

df["amount_to_orig_balance"] = (
    df["amount"] /
    (df["oldbalanceOrg"] + 1)
).clip(0,10000).astype("float32")

df["amount_to_dest_balance"] = (
    df["amount"] /
    (df["oldbalanceDest"] + 1)
).clip(0,10000).astype("float32")

df["orig_zero_after"] = (
    df["newbalanceOrig"] == 0
).astype("int8")

df["dest_zero_before"] = (
    df["oldbalanceDest"] == 0
).astype("int8")

# ==========================================================
# ENCODING
# ==========================================================

type_map = {
    "PAYMENT":0,
    "TRANSFER":1,
    "CASH_OUT":2,
    "DEBIT":3,
    "CASH_IN":4
}

print("\nMapping Encoding")

for k,v in type_map.items():
    print(f"{k} -> {v}")

plt.figure(figsize=(7,4))

df["type"].value_counts().plot(kind="bar")

plt.title("Distribusi Jenis Transaksi")

plt.tight_layout()

plt.savefig(
    "reports/jenis_transaksi.png",
    dpi=300
)

plt.close()

df["type_enc"] = (
    df["type"]
    .map(type_map)
    .fillna(-1)
    .astype("int8")
)

df = df.drop("type",axis=1)

# ==========================================================
# MEMISAHKAN FEATURE DAN TARGET
# ==========================================================

X = df.drop("isFraud",axis=1)
y = df["isFraud"]

plt.figure(figsize=(6,4))

y.value_counts().plot(kind="bar")

plt.title("Distribusi Kelas Fraud")

plt.xlabel("Class")

plt.ylabel("Jumlah")

plt.tight_layout()

plt.savefig(
    "reports/distribusi_fraud.png",
    dpi=300
)

plt.close()

feature_names = X.columns.tolist()

print("\nFeature")

print(feature_names)

print("\nDistribusi Target")

print(y.value_counts())

print(f"\nFraud Rate : {y.mean()*100:.4f}%")

# ==========================================================
# STEP 3 - TRAIN TEST SPLIT
# ==========================================================

print("\n" + "="*60)
print("STEP 3 - Train Test Split")
print("="*60)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    stratify=y,
    random_state=42
)

print("\nUkuran Data")

print(f"X_train : {X_train.shape}")
print(f"X_test  : {X_test.shape}")

print(f"y_train : {y_train.shape}")
print(f"y_test  : {y_test.shape}")

print("\nDistribusi Training")

print(y_train.value_counts())

print("\nDistribusi Testing")

print(y_test.value_counts())

# ==========================================================
# STEP 4 - STANDARD SCALER
# ==========================================================

print("\n" + "="*60)
print("STEP 4 - StandardScaler")
print("="*60)

print("\nData Sebelum StandardScaler")

print(X_train.head())

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)

X_test_scaled = scaler.transform(X_test)

scaled_df = pd.DataFrame(
    X_train_scaled,
    columns=X_train.columns
)

print("\nData Setelah StandardScaler")

print(scaled_df.head())

# ==========================================================
# STEP 5 - SMOTE
# ==========================================================

print("\n" + "=" * 60)
print("STEP 5 - SMOTE")
print("=" * 60)

MAX_SMOTE_MAJORITY = 300_000

# -----------------------------
# Ambil index fraud & non fraud
# -----------------------------
fraud_idx = np.where(y_train == 1)[0]
non_fraud_idx = np.where(y_train == 0)[0]

print("\nJumlah Data Training")
print(f"Fraud      : {len(fraud_idx):,}")
print(f"Non Fraud  : {len(non_fraud_idx):,}")

# -----------------------------
# Sampling sebagian data mayoritas
# agar proses SMOTE lebih ringan
# -----------------------------
rng = np.random.default_rng(42)

sampled_nf = rng.choice(
    non_fraud_idx,
    size=min(MAX_SMOTE_MAJORITY, len(non_fraud_idx)),
    replace=False
)

smote_idx = np.concatenate([
    fraud_idx,
    sampled_nf
])

X_smote_in = X_train_scaled[smote_idx]
y_smote_in = y_train.iloc[smote_idx].values

# ==========================================================
# Visualisasi Sebelum SMOTE
# ==========================================================

print("\nDistribusi Sebelum SMOTE")
print(pd.Series(y_smote_in).value_counts())

plt.figure(figsize=(5,4))

pd.Series(y_smote_in).value_counts().plot(
    kind="bar"
)

plt.title("Distribusi Data Sebelum SMOTE")
plt.xlabel("Class")
plt.ylabel("Jumlah")

plt.tight_layout()

plt.savefig(
    "reports/sebelum_smote.png",
    dpi=300
)

plt.close()

# ==========================================================
# Proses SMOTE
# ==========================================================

smote = SMOTE(
    random_state=42,
    sampling_strategy=0.2
)

X_sm, y_sm = smote.fit_resample(
    X_smote_in,
    y_smote_in
)

# ==========================================================
# Visualisasi Setelah SMOTE
# ==========================================================

print("\nDistribusi Setelah SMOTE")
print(pd.Series(y_sm).value_counts())

plt.figure(figsize=(5,4))

pd.Series(y_sm).value_counts().plot(
    kind="bar"
)

plt.title("Distribusi Data Setelah SMOTE")
plt.xlabel("Class")
plt.ylabel("Jumlah")

plt.tight_layout()

plt.savefig(
    "reports/setelah_smote.png",
    dpi=300
)

plt.close()

# ==========================================================
# Menggabungkan kembali dengan data mayoritas
# yang tidak digunakan saat proses SMOTE
# ==========================================================

remaining_idx = np.setdiff1d(
    non_fraud_idx,
    sampled_nf
)

X_remaining = X_train_scaled[
    remaining_idx
]

y_remaining = y_train.iloc[
    remaining_idx
].values

X_train_final = np.vstack([
    X_sm,
    X_remaining
])

y_train_final = np.concatenate([
    y_sm,
    y_remaining
])

# ==========================================================
# Shuffle Dataset
# ==========================================================

shuffle_idx = rng.permutation(
    len(X_train_final)
)

X_train_final = X_train_final[
    shuffle_idx
]

y_train_final = y_train_final[
    shuffle_idx
]

# Menghemat RAM
X_train_final = X_train_final.astype(
    np.float32
)

# ==========================================================
# Informasi Hasil SMOTE
# ==========================================================

print("\nDistribusi Akhir Data Training")

print(pd.Series(y_train_final).value_counts())

print("\nShape Setelah SMOTE")
print(X_train_final.shape)

print("\nTipe Data")
print(X_train_final.dtype)

# ==========================================================
# STEP 6 - RANDOM FOREST
# ==========================================================

print("\n" + "=" * 60)
print("STEP 6 - Training Random Forest")
print("=" * 60)

t0 = time.time()

rf_model = RandomForestClassifier(
    n_estimators=100,
    max_depth=12,
    max_features="sqrt",
    min_samples_leaf=10,
    max_samples=0.1,
    class_weight="balanced_subsample",
    n_jobs=2,
    random_state=42,
    verbose=1
)

rf_model.fit(
    X_train_final,
    y_train_final
)

print(f"\nTraining selesai dalam {time.time()-t0:.2f} detik")
print(f"Jumlah Pohon : {rf_model.n_estimators}")
print(f"Kedalaman Maksimum : {rf_model.max_depth}")

# ==========================================================
# STEP 7 - XGBoost
# ==========================================================

print("\n" + "=" * 60)
print("STEP 7 - Training XGBoost")
print("=" * 60)

t0 = time.time()

neg_count = (y_train_final == 0).sum()
pos_count = (y_train_final == 1).sum()

scale_pw = float(neg_count / pos_count)

print(f"scale_pos_weight : {scale_pw:.2f}")

xgb_model = xgb.XGBClassifier(

    n_estimators=500,

    learning_rate=0.05,

    max_depth=6,

    subsample=0.8,

    colsample_bytree=0.8,

    min_child_weight=10,

    gamma=1,

    reg_alpha=0.1,

    reg_lambda=1,

    scale_pos_weight=scale_pw,

    base_score=0.5,

    tree_method="hist",

    eval_metric="aucpr",

    early_stopping_rounds=20,

    random_state=42,

    n_jobs=-1,

    verbosity=1

)

eval_size = min(50000, len(X_test_scaled))

xgb_model.fit(

    X_train_final,

    y_train_final,

    eval_set=[

        (

            X_test_scaled[:eval_size],

            y_test.values[:eval_size]

        )

    ],

    verbose=50

)

print(f"\nTraining selesai dalam {time.time()-t0:.2f} detik")

print(f"Best Iteration : {xgb_model.best_iteration}")

# ==========================================================
# STEP 8 - EVALUATION
# ==========================================================

print("\n" + "=" * 60)
print("STEP 8 - Evaluation")
print("=" * 60)


def evaluate(name, model, X, y_true):

    y_pred = model.predict(X)

    y_prob = model.predict_proba(X)[:,1]

    roc = roc_auc_score(y_true, y_prob)

    pr_auc = average_precision_score(y_true, y_prob)

    cm = confusion_matrix(y_true, y_pred)

    # ----------------------------------------
    # ROC CURVE
    # ----------------------------------------

    fpr, tpr, _ = roc_curve(
        y_true,
        y_prob
    )

    plt.figure(figsize=(6,6))

    plt.plot(
        fpr,
        tpr,
        label=f"AUC = {roc:.4f}"
    )

    plt.plot(
        [0,1],
        [0,1],
        "--"
    )

    plt.xlabel("False Positive Rate")

    plt.ylabel("True Positive Rate")

    plt.title(f"ROC Curve - {name}")

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        f"reports/{name.lower().replace(' ','_')}_roc.png",
        dpi=300
    )

    plt.close()

    # ----------------------------------------
    # CONFUSION MATRIX
    # ----------------------------------------

    disp = ConfusionMatrixDisplay(

        confusion_matrix=cm,

        display_labels=["Normal","Fraud"]

    )

    disp.plot(cmap="Blues")

    plt.title(f"Confusion Matrix - {name}")

    plt.tight_layout()

    plt.savefig(
        f"reports/{name.lower().replace(' ','_')}_cm.png",
        dpi=300
    )

    plt.close()

    report = classification_report(

        y_true,

        y_pred,

        target_names=["Normal","Fraud"]

    )

    print("\n"+"="*60)

    print(name)

    print("="*60)

    print(report)

    print("ROC AUC :",roc)

    print("PR AUC :",pr_auc)

    with open(

        f"reports/{name.lower().replace(' ','_')}_report.txt",

        "w"

    ) as f:

        f.write(report)

    return roc, pr_auc


rf_metrics = evaluate(

    "Random Forest",

    rf_model,

    X_test_scaled,

    y_test

)

xgb_metrics = evaluate(

    "XGBoost",

    xgb_model,

    X_test_scaled,

    y_test

)

# ==========================================================
# STEP 9 - FEATURE IMPORTANCE
# ==========================================================

print("\n" + "=" * 60)
print("STEP 9 - Feature Importance")
print("=" * 60)

models = {

    "Random Forest": rf_model,

    "XGBoost": xgb_model

}

for model_name, model in models.items():

    importance = pd.DataFrame({

        "feature": feature_names,

        "importance": model.feature_importances_

    })

    importance = importance.sort_values(

        "importance",

        ascending=False

    )

    print("\n")

    print(model_name)

    print(importance)

    importance.to_csv(

        f"reports/{model_name.lower().replace(' ','_')}_feature_importance.csv",

        index=False

    )

    plt.figure(figsize=(8,6))

    plt.barh(

        importance["feature"],

        importance["importance"]

    )

    plt.gca().invert_yaxis()

    plt.xlabel("Importance Score")

    plt.ylabel("Feature")

    plt.title(f"Feature Importance - {model_name}")

    plt.tight_layout()

    plt.savefig(

        f"reports/{model_name.lower().replace(' ','_')}_feature_importance.png",

        dpi=300

    )

    plt.close()

# ==========================================================
# STEP 10 - SAVE MODEL
# ==========================================================

print("\n" + "=" * 60)
print("STEP 10 - Save Model")
print("=" * 60)

joblib.dump(

    rf_model,

    "models/rf_smote.pkl",

    compress=3

)

joblib.dump(

    xgb_model,

    "models/xgb_smote.pkl",

    compress=3

)

joblib.dump(

    scaler,

    "models/scaler.pkl",

    compress=3

)

joblib.dump(

    feature_names,

    "models/feature_names.pkl"

)

print("\nSemua model berhasil disimpan.")

print("""

models/

├── rf_smote.pkl

├── xgb_smote.pkl

├── scaler.pkl

├── feature_names.pkl

reports/

├── random_forest_cm.png

├── random_forest_roc.png

├── xgboost_cm.png

├── xgboost_roc.png

├── random_forest_feature_importance.png

├── xgboost_feature_importance.png

├── random_forest_report.txt

├── xgboost_report.txt

""")