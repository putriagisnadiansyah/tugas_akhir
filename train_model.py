# train_models.py
# Tujuan: Melatih Random Forest dan XGBoost dengan SMOTE untuk deteksi fraud
# Keterkaitan POJK 11/2022: Mendukung implementasi sistem deteksi insiden siber (Pasal 5 & 6)

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from imblearn.over_sampling import SMOTE
import xgboost as xgb
import joblib
import os

# Membuat folder models jika belum ada
os.makedirs('models', exist_ok=True)

# 1. Load dataset (Pastikan file ada di data/transactions.csv)
print("Memuat dataset...")
df = pd.read_csv('dataset/dataset.csv')

# 2. Feature engineering (sesuai dataset PaySim)
# Drop kolom yang tidak diperlukan
df = df.drop(['nameOrig', 'nameDest', 'isFlaggedFraud'], axis=1)

# One-hot encoding untuk tipe transaksi
df = pd.get_dummies(df, columns=['type'], drop_first=True)

# 3. Pisahkan fitur dan target
X = df.drop('isFraud', axis=1)
y = df['isFraud']

print(f"Distribusi kelas:\n{y.value_counts()}")

# 4. Split data (stratify untuk menjaga proporsi kelas)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# 5. Scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 6. SMOTE hanya pada data training
print("Menerapkan SMOTE pada data training...")
smote = SMOTE(random_state=42, sampling_strategy=0.2)  # 20% dari kelas mayoritas
X_train_resampled, y_train_resampled = smote.fit_resample(X_train_scaled, y_train)

print(f"Setelah SMOTE: {pd.Series(y_train_resampled).value_counts()}")

# 7. Training Random Forest dengan SMOTE
print("\nMelatih Random Forest + SMOTE...")
rf_model = RandomForestClassifier(
    n_estimators=100,
    max_depth=10,
    random_state=42,
    n_jobs=-1
)
rf_model.fit(X_train_resampled, y_train_resampled)

# 8. Training XGBoost dengan SMOTE
print("Melatih XGBoost + SMOTE...")
xgb_model = xgb.XGBClassifier(
    n_estimators=200,
    learning_rate=0.05,
    max_depth=6,
    eval_metric='logloss',
    use_label_encoder=False,
    random_state=42
)
xgb_model.fit(X_train_resampled, y_train_resampled)

# 9. Simpan model, scaler, dan feature names
joblib.dump(rf_model, 'models/rf_smote.pkl')
joblib.dump(xgb_model, 'models/xgb_smote.pkl')
joblib.dump(scaler, 'models/scaler.pkl')
joblib.dump(X.columns.tolist(), 'models/feature_names.pkl')

print("Semua model dan artifacts berhasil disimpan di folder 'models/'")
