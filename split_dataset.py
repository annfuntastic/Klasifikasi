import os
import pandas as pd
from sklearn.model_selection import train_test_split

# 1. Muat dataset hasil preprocessing
input_path = os.path.join("data", "dataset_cleaned.csv")
df = pd.read_csv(input_path)

print(f"Total data bersih: {len(df)}")
print("Distribusi label keseluruhan:")
print(df['id_label'].value_counts())

# 2. Split tahap pertama: 80% Train, 20% Temp (Validation + Test)
train_df, temp_df = train_test_split(
    df,
    test_size=0.20,
    random_state=42,
    stratify=df['id_label']  # Menjaga rasio kelas 0 dan 1 tetap seimbang
)

# 3. Split tahap kedua: Bagi 20% Temp menjadi 10% Validation dan 10% Test
val_df, test_df = train_test_split(
    temp_df,
    test_size=0.50,
    random_state=42,
    stratify=temp_df['id_label']
)

# 4. Reset index dan simpan ke folder data/
train_df = train_df.reset_index(drop=True)
val_df = val_df.reset_index(drop=True)
test_df = test_df.reset_index(drop=True)

train_df.to_csv(os.path.join("data", "train.csv"), index=False)
val_df.to_csv(os.path.join("data", "val.csv"), index=False)
test_df.to_csv(os.path.join("data", "test.csv"), index=False)

print("\n=== HASIL SPLITTING DATASET ===")
print(f"Train set      : {len(train_df)} baris | Label 1: {train_df['id_label'].sum()}")
print(f"Validation set : {len(val_df)} baris | Label 1: {val_df['id_label'].sum()}")
print(f"Test set       : {len(test_df)} baris | Label 1: {test_df['id_label'].sum()}")
print("\nFile train.csv, val.csv, dan test.csv berhasil disimpan di folder data/!")