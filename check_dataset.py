import pandas as pd

# Membaca dataset
df = pd.read_csv("dataset/dataset.csv")  # sesuaikan dengan nama file

print("=" * 60)
print("5 Data Pertama")
print(df.head())

print("\n" + "=" * 60)
print("Informasi Dataset")
print(df.info())

print("\n" + "=" * 60)
print("Ukuran Dataset")
print(df.shape)

print("\n" + "=" * 60)
print("Statistik Deskriptif")
print(df.describe())