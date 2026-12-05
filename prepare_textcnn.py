import os
import json
import torch
import numpy as np
import pandas as pd
from collections import Counter

def text_to_tensor(df, word2idx, max_len):
    sequences = []
    for text in df["text_textcnn"].astype(str):
        words = text.split()[:max_len]
        seq = [word2idx.get(w, word2idx["<UNK>"]) for w in words]
        seq += [word2idx["<PAD>"]] * (max_len - len(seq))
        sequences.append(seq)
    return {
        "input_ids": torch.tensor(sequences, dtype=torch.long),
        "labels": torch.tensor(df["id_label"].values, dtype=torch.long)
    }

if __name__ == "__main__":
    train_df = pd.read_csv(os.path.join("data", "train.csv"))
    val_df = pd.read_csv(os.path.join("data", "val.csv"))
    test_df = pd.read_csv(os.path.join("data", "test.csv"))

    # 1. Bangun Vocabulary hanya dari train_df asli (min_freq = 2)
    counter = Counter()
    for text in train_df["text_textcnn"].astype(str):
        counter.update(text.split())

    word2idx = {"<PAD>": 0, "<UNK>": 1}
    for word, freq in counter.items():
        if freq >= 2:
            word2idx[word] = len(word2idx)

    # 2. Tentukan MAX_LEN dari persentil 99 data train asli (minimal 24, maksimal 100)
    word_lens = [len(str(t).split()) for t in train_df["text_textcnn"]]
    max_len = int(np.clip(np.percentile(word_lens, 99), 24, 100))

    print(f"Ukuran Vocabulary TextCNN : {len(word2idx)}")
    print(f"MAX_LEN TextCNN           : {max_len}")

    # 3. Partial Oversampling 5:1 KHUSUS pada data train untuk TextCNN
    df_neg = train_df[train_df["id_label"] == 0]
    df_pos = train_df[train_df["id_label"] == 1]
    df_pos_over = df_pos.sample(n=len(df_pos) * 5, replace=True, random_state=42)
    train_cnn_df = pd.concat([df_neg, df_pos_over]).sample(frac=1, random_state=42).reset_index(drop=True)
    print(f"Distribusi Train TextCNN setelah Partial Oversampling:\n{train_cnn_df['id_label'].value_counts().to_dict()}")

    # 4. Simpan config, vocabulary, dan tensor
    with open(os.path.join("data", "word2idx.json"), "w") as f:
        json.dump(word2idx, f)

    with open(os.path.join("data", "textcnn_config.json"), "w") as f:
        json.dump({"vocab_size": len(word2idx), "max_len": max_len}, f)

    # Simpan train versi oversampled (untuk train_textcnn.py) & versi asli (untuk hybrid.py)
    torch.save(text_to_tensor(train_cnn_df, word2idx, max_len), os.path.join("data", "textcnn_train_over.pt"))
    torch.save(text_to_tensor(train_df, word2idx, max_len), os.path.join("data", "textcnn_train_orig.pt"))
    torch.save(text_to_tensor(val_df, word2idx, max_len), os.path.join("data", "textcnn_val.pt"))
    torch.save(text_to_tensor(test_df, word2idx, max_len), os.path.join("data", "textcnn_test.pt"))

    print("Selesai! Data TextCNN tersimpan di folder data/.")