# train_cpu.py
# Optimized for CPU - Fast Training for Large Datasets (6M+ rows)
# POJK 11/2022 Compliance: Capped SMOTE strategy for RAM efficiency

import pandas as pd
import numpy as np
import os
import time
import joblib
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report, roc_auc_score,
    average_precision_score, confusion_matrix
)
from imblearn.over_sampling import SMOTE
import xgboost as xgb

# Buat folder output
os.makedirs('models', exist_ok=True)
os.makedirs('reports', exist_ok=True)

# ── 1. LOAD DATASET (RAM-Efficient) ──────────────────────────────────────────
print("=" * 60)
print("STEP 1 — Loading dataset...")
t0 = time.time()

DTYPE_MAP = {
    'step':             'int32',
    'amount':           'float32',
    'oldbalanceOrg':    'float32',
    'newbalanceOrig':   'float32',
    'oldbalanceDest':   'float32',
    'newbalanceDest':   'float32',
    'isFraud':          'int8',
}

# Gunakan usecols untuk menghemat RAM
cols_to_use = ['step', 'type', 'amount', 'oldbalanceOrg', 'newbalanceOrig', 
               'oldbalanceDest', 'newbalanceDest', 'isFraud']

df = pd.read_csv(
    'dataset/dataset.csv',
    dtype=DTYPE_MAP,
    usecols=cols_to_use,
    engine='c',
    low_memory=False
)
print(f"  Loaded {len(df):,} rows in {time.time()-t0:.1f}s")

# ── 2. FEATURE ENGINEERING ──────────────────────────────────────────────────
print("\nSTEP 2 — Feature engineering...")

# Fitur krusial untuk deteksi fraud (selisih saldo)
df['orig_balance_diff'] = (df['oldbalanceOrg'] - df['newbalanceOrig'] - df['amount']).abs().astype('float32')
df['dest_balance_diff'] = (df['newbalanceDest'] - df['oldbalanceDest'] - df['amount']).abs().astype('float32')

# Fitur rasio (clip untuk menghindari nilai tak hingga)
df['amount_to_orig_balance'] = (df['amount'] / (df['oldbalanceOrg'] + 1)).clip(0, 1000).astype('float32')
df['amount_to_dest_balance'] = (df['amount'] / (df['oldbalanceDest'] + 1)).clip(0, 1000).astype('float32')

# Flag saldo nol
df['orig_zero_after'] = (df['newbalanceOrig'] == 0).astype('int8')
df['dest_zero_before'] = (df['oldbalanceDest'] == 0).astype('int8')

# Encoding Tipe Transaksi
type_map = {'PAYMENT': 0, 'TRANSFER': 1, 'CASH_OUT': 2, 'DEBIT': 3, 'CASH_IN': 4}
df['type_enc'] = df['type'].map(type_map).fillna(-1).astype('int8')
df = df.drop('type', axis=1)

X = df.drop('isFraud', axis=1)
y = df['isFraud']

feature_names = X.columns.tolist()
print(f"  Fitur yang digunakan: {feature_names}")

# ── 3. TRAIN/TEST SPLIT ─────────────────────────────────────────────────────
print("\nSTEP 3 — Splitting data (80/20 stratified)...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# ── 4. SCALING ─────────────────────────────────────────────────────────────
print("\nSTEP 4 — Scaling...")
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

# ── 5. CAPPED SMOTE (RAM SAVER) ─────────────────────────────────────────────
# Menjalankan SMOTE pada 5 juta data Normal akan membuat RAM jebol.
# Strategi: Ambil maksimal 200.000 data normal untuk digabungkan dengan fraud, lalu di-SMOTE.
print("\nSTEP 5 — Resampling (Capped SMOTE strategy)...")
t_res = time.time()

MAX_SMOTE_MAJORITY = 200_000 

fraud_idx = np.where(y_train == 1)[0]
non_fraud_idx = np.where(y_train == 0)[0]

# Sampling data normal agar tidak over-memory
rng = np.random.default_rng(42)
sampled_nf = rng.choice(non_fraud_idx, size=min(MAX_SMOTE_MAJORITY, len(non_fraud_idx)), replace=False)
smote_idx = np.concatenate([fraud_idx, sampled_nf])

X_smote_in = X_train_scaled[smote_idx]
y_smote_in = y_train.iloc[smote_idx].values

# Terapkan SMOTE pada subset tersebut
smote = SMOTE(random_state=42, sampling_strategy=0.2, n_jobs=-1)
X_sm, y_sm = smote.fit_resample(X_smote_in, y_smote_in)

# Ambil sisa data normal yang tidak ikut di-SMOTE untuk digabungkan kembali
remaining_idx = np.setdiff1d(non_fraud_idx, sampled_nf)
X_remaining = X_train_scaled[remaining_idx]
y_remaining = y_train.iloc[remaining_idx].values

X_train_final = np.vstack([X_sm, X_remaining])
y_train_final = np.concatenate([y_sm, y_remaining])

# Acak ulang (shuffle) agar urutannya tidak berantakan
shuffle_idx = rng.permutation(len(X_train_final))
X_train_final = X_train_final[shuffle_idx]
y_train_final = y_train_final[shuffle_idx]

print(f"  Resampling selesai dalam {time.time()-t_res:.1f}s")
print(f"  Distribusi Kelas Baru: {pd.Series(y_train_final).value_counts().to_dict()}")

# ── 6. TRAINING RANDOM FOREST ──────────────────────────────────────────────
print("\nSTEP 6 — Training Random Forest (Optimized)...")
t_rf = time.time()
rf_model = RandomForestClassifier(
    n_estimators=100, 
    max_depth=12,
    max_features='sqrt',
    max_samples=0.7, # Subsampling per pohon agar training di CPU lebih cepat
    n_jobs=-1, 
    random_state=42
)
rf_model.fit(X_train_final, y_train_final)
print(f"  RF Trained in {time.time()-t_rf:.1f}s")

# ── 7. TRAINING XGBOOST ────────────────────────────────────────────────────
print("\nSTEP 7 — Training XGBoost (Histogram Method)...")
t_xgb = time.time()

neg_count = (y_train_final == 0).sum()
pos_count = (y_train_final == 1).sum()

# PERBAIKAN SHAP: Dibungkus float() agar tidak error di Streamlit
scale_pw = float(neg_count / pos_count)

xgb_model = xgb.XGBClassifier(
    n_estimators=300,
    learning_rate=0.1,
    max_depth=6,
    tree_method='hist', # Metode paling cepat untuk CPU
    scale_pos_weight=scale_pw,
    base_score=0.5,     # PERBAIKAN SHAP: Wajib ada agar format pkl-nya rapi
    n_jobs=-1,
    random_state=42,
    eval_metric='aucpr'
)

xgb_model.fit(X_train_final, y_train_final)
print(f"  XGBoost Trained in {time.time()-t_xgb:.1f}s")

# ── 8. EVALUATION ──────────────────────────────────────────────────────────
print("\nSTEP 8 — Evaluation...")

def evaluate(name, model, X_t, y_t):
    y_pred = model.predict(X_t)
    y_proba = model.predict_proba(X_t)[:, 1]
    
    print(f"\n--- Report: {name} ---")
    print(f"PR-AUC: {average_precision_score(y_t, y_proba):.4f}")
    print(confusion_matrix(y_t, y_pred))
    report_str = classification_report(y_t, y_pred, target_names=['Normal', 'Fraud'])
    print(report_str)
    
    # Simpan hasil report
    with open(f'reports/{name.lower().replace(" ", "_")}_report.txt', 'w') as f:
        f.write(report_str)

evaluate("Random Forest", rf_model, X_test_scaled, y_test)
evaluate("XGBoost", xgb_model, X_test_scaled, y_test)

# ── 9. SAVE ARTIFACTS ──────────────────────────────────────────────────────
print("\nSTEP 9 — Saving artifacts...")
joblib.dump(rf_model, 'models/rf_smote.pkl', compress=3)
joblib.dump(xgb_model, 'models/xgb_smote.pkl', compress=3)
joblib.dump(scaler, 'models/scaler.pkl', compress=3)
joblib.dump(feature_names, 'models/feature_names.pkl')

print("\n✅ SELESAI! Semua model tersimpan di folder models/")