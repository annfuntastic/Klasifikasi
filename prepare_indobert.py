import os
import json
import torch
import numpy as np
import pandas as pd
from transformers import AutoTokenizer

MODEL_NAME = "indobenchmark/indobert-base-p1"

def encode_dataset(df, tokenizer, max_len):
    enc = tokenizer(
        df["text_indobert"].astype(str).tolist(),
        truncation=True,
        padding="max_length",
        max_length=max_len,
        return_tensors="pt"
    )
    return {
        "input_ids": enc["input_ids"],
        "attention_mask": enc["attention_mask"],
        "labels": torch.tensor(df["id_label"].values, dtype=torch.long)
    }

if __name__ == "__main__":
    print(f"Memuat tokenizer {MODEL_NAME}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    train_df = pd.read_csv(os.path.join("data", "train.csv"))
    val_df = pd.read_csv(os.path.join("data", "val.csv"))
    test_df = pd.read_csv(os.path.join("data", "test.csv"))

    # Tentukan MAX_LEN otomatis dari persentil 99 panjang token data train (minimal 32, maksimal 128)
    token_lens = [len(tokenizer.encode(str(t), truncation=False)) for t in train_df["text_indobert"]]
    max_len = int(np.clip(np.percentile(token_lens, 99), 32, 128))
    print(f"MAX_LEN IndoBERT ditetapkan: {max_len}")

    with open(os.path.join("data", "indobert_config.json"), "w") as f:
        json.dump({"model_name": MODEL_NAME, "max_len": max_len}, f)

    print("Melakukan tokenisasi & menyimpan tensor...")
    torch.save(encode_dataset(train_df, tokenizer, max_len), os.path.join("data", "indobert_train.pt"))
    torch.save(encode_dataset(val_df, tokenizer, max_len), os.path.join("data", "indobert_val.pt"))
    torch.save(encode_dataset(test_df, tokenizer, max_len), os.path.join("data", "indobert_test.pt"))

    print("Selesai! Data IndoBERT tersimpan di folder data/.")