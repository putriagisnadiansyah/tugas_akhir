import pandas as pd

print("Membaca dataset utama yang berisi 6 Juta baris (mohon tunggu sebentar)...")
# Sesuaikan 'dataset/dataset.csv' dengan path/nama file Kaggle asli milikmu
df = pd.read_csv('dataset/dataset.csv')

print("Memisahkan data Fraud dan Normal...")
# Ambil semua data fraud
df_fraud = df[df['isFraud'] == 1]

# Ambil sampel data normal secara acak sebanyak 15.000 saja
df_normal = df[df['isFraud'] == 0].sample(n=15000, random_state=42)

print("Menggabungkan dan membuat file demo...")
# Gabungkan keduanya menjadi data khusus demo
df_demo = pd.concat([df_fraud, df_normal])

# Acak urutannya agar data fraud dan normal bercampur
df_demo = df_demo.sample(frac=1, random_state=42).reset_index(drop=True)

# Simpan menjadi file baru
df_demo.to_csv('dataset/data_demo_sidang.csv', index=False)
print("✅ SELESAI! File 'dataset/data_demo_sidang.csv' berhasil dibuat.")