import os
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import f1_score, accuracy_score
import numpy as np
import pandas as pd
from evaluate_utils import evaluate_and_save, plot_training_history

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

class TextCNN(nn.Module):
    def __init__(self, vocab_size, embed_dim=128, num_filters=100, filter_sizes=(3, 4, 5), dropout=0.5, num_classes=2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.convs = nn.ModuleList([
            nn.Conv1d(in_channels=embed_dim, out_channels=num_filters, kernel_size=fs)
            for fs in filter_sizes
        ])
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(num_filters * len(filter_sizes), num_classes)

    def forward(self, x):
        embedded = self.embedding(x).permute(0, 2, 1)
        conv_outs = [F.relu(conv(embedded)) for conv in self.convs]
        pooled = [F.max_pool1d(c, kernel_size=c.shape[2]).squeeze(2) for c in conv_outs]
        cat = self.dropout(torch.cat(pooled, dim=1))
        return self.fc(cat)

def evaluate_loader(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    all_probs, all_labels = [], []
    with torch.no_grad():
        for x, y in loader:
            x, y_dev = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            logits = model(x)
            loss = criterion(logits, y_dev)
            probs = torch.softmax(logits, dim=1)[:, 1]
            total_loss += loss.item()
            all_probs.extend(probs.cpu().numpy())
            all_labels.extend(y.numpy())
    return total_loss / len(loader), np.array(all_probs), np.array(all_labels)

def find_best_threshold(y_true, y_probs):
    best_t, best_f1 = 0.5, 0.0
    for t in np.arange(0.10, 0.91, 0.02):
        preds = (y_probs >= t).astype(int)
        score = f1_score(y_true, preds, pos_label=1, zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_t = float(t)
    return best_t, best_f1

if __name__ == "__main__":
    RESULT_DIR = os.path.join("results", "textcnn")
    os.makedirs("models", exist_ok=True)
    os.makedirs(RESULT_DIR, exist_ok=True)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU tidak terdeteksi!")

    torch.cuda.empty_cache()
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(0)
    print(f"Menggunakan GPU: {gpu_name}")

    with open(os.path.join("data", "textcnn_config.json")) as f:
        cfg = json.load(f)

    train_data = torch.load(os.path.join("data", "textcnn_train_over.pt"))
    val_data = torch.load(os.path.join("data", "textcnn_val.pt"))
    test_data = torch.load(os.path.join("data", "textcnn_test.pt"))

    BATCH_SIZE = 64
    EPOCHS = 15
    LR = 1e-3

    train_loader = DataLoader(TensorDataset(train_data["input_ids"], train_data["labels"]), batch_size=BATCH_SIZE, shuffle=True, pin_memory=True)
    val_loader = DataLoader(TensorDataset(val_data["input_ids"], val_data["labels"]), batch_size=BATCH_SIZE, pin_memory=True)
    test_loader = DataLoader(TensorDataset(test_data["input_ids"], test_data["labels"]), batch_size=BATCH_SIZE, pin_memory=True)

    model = TextCNN(vocab_size=cfg["vocab_size"], embed_dim=128, num_filters=100, filter_sizes=(3, 4, 5), dropout=0.5).to(device)
    class_weights = torch.tensor([1.0, 2.5], dtype=torch.float).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)

    best_val_f1 = 0.0
    model_save_path = os.path.join("models", "best_textcnn.pt")
    history = []

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0.0
        train_preds, train_targets = [], []

        for x, y in train_loader:
            optimizer.zero_grad()
            x, y_dev = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            logits = model(x)
            loss = criterion(logits, y_dev)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            train_preds.extend(torch.argmax(logits, dim=1).cpu().numpy())
            train_targets.extend(y.numpy())

        train_loss = total_loss / len(train_loader)
        train_acc = accuracy_score(train_targets, train_preds)

        val_loss, val_probs, val_labels = evaluate_loader(model, val_loader, criterion, device)
        t_opt, val_f1 = find_best_threshold(val_labels, val_probs)
        val_acc = accuracy_score(val_labels, (val_probs >= t_opt).astype(int))

        print(f"Epoch {epoch+1:02d}/{EPOCHS} | Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f} | Val F1 (t={t_opt:.2f}): {val_f1:.4f}")
        history.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_loss,
            "val_acc": val_acc,
            "val_best_threshold": t_opt,
            "val_f1_class1": val_f1
        })

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            torch.save(model.state_dict(), model_save_path)

    history_df = pd.DataFrame(history)
    history_df.to_csv(os.path.join(RESULT_DIR, "training_history.csv"), index=False)
    plot_training_history(history_df, RESULT_DIR, "TextCNN")

    # Evaluasi Akhir Test Set
    model.load_state_dict(torch.load(model_save_path))
    _, val_probs, val_labels = evaluate_loader(model, val_loader, criterion, device)
    best_thresh, _ = find_best_threshold(val_labels, val_probs)

    test_loss, test_probs, test_labels = evaluate_loader(model, test_loader, criterion, device)
    evaluate_and_save(test_labels, test_probs, test_loss, best_thresh, RESULT_DIR, "TextCNN", gpu_name, cmap="Greens", line_color="green")