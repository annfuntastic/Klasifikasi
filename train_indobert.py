import os
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
from transformers import AutoModelForSequenceClassification, get_linear_schedule_with_warmup
from sklearn.metrics import f1_score, accuracy_score
import numpy as np
import pandas as pd
from tqdm import tqdm
from evaluate_utils import evaluate_and_save, plot_training_history

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

class FocalLoss(nn.Module):
    def __init__(self, alpha=0.80, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits, targets):
        ce_loss = F.cross_entropy(logits, targets, reduction="none")
        pt = torch.exp(-ce_loss)
        alpha_t = torch.where(targets == 1, self.alpha, 1.0 - self.alpha)
        loss = alpha_t * ((1.0 - pt) ** self.gamma) * ce_loss
        return loss.mean()

def evaluate_loader(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    all_probs, all_labels = [], []
    with torch.no_grad():
        for input_ids, attention_mask, labels in loader:
            input_ids = input_ids.to(device, non_blocking=True)
            attention_mask = attention_mask.to(device, non_blocking=True)
            labels_dev = labels.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                loss = criterion(outputs.logits, labels_dev)
                probs = torch.softmax(outputs.logits, dim=1)[:, 1]
            total_loss += loss.item()
            all_probs.extend(probs.cpu().numpy())
            all_labels.extend(labels.numpy())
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
    RESULT_DIR = os.path.join("results", "indobert")
    os.makedirs("models", exist_ok=True)
    os.makedirs(RESULT_DIR, exist_ok=True)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU tidak terdeteksi!")
    
    torch.cuda.empty_cache()
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(0)
    print(f"Menggunakan GPU: {gpu_name}")

    with open(os.path.join("data", "indobert_config.json")) as f:
        cfg = json.load(f)

    train_data = torch.load(os.path.join("data", "indobert_train.pt"))
    val_data = torch.load(os.path.join("data", "indobert_val.pt"))
    test_data = torch.load(os.path.join("data", "indobert_test.pt"))

    BATCH_SIZE = 32
    EPOCHS = 4
    LR = 2e-5

    train_loader = DataLoader(TensorDataset(train_data["input_ids"], train_data["attention_mask"], train_data["labels"]), batch_size=BATCH_SIZE, shuffle=True, pin_memory=True)
    val_loader = DataLoader(TensorDataset(val_data["input_ids"], val_data["attention_mask"], val_data["labels"]), batch_size=BATCH_SIZE, pin_memory=True)
    test_loader = DataLoader(TensorDataset(test_data["input_ids"], test_data["attention_mask"], test_data["labels"]), batch_size=BATCH_SIZE, pin_memory=True)

    model = AutoModelForSequenceClassification.from_pretrained(cfg["model_name"], num_labels=2).to(device)
    criterion = FocalLoss(alpha=0.80, gamma=2.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    total_steps = len(train_loader) * EPOCHS
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=int(0.1 * total_steps), num_training_steps=total_steps)
    scaler = torch.amp.GradScaler("cuda")

    best_val_f1 = 0.0
    model_save_path = os.path.join("models", "best_indobert.pt")
    history = []

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0.0
        train_preds, train_targets = [], []

        for input_ids, attention_mask, labels in tqdm(train_loader, desc=f"IndoBERT Epoch {epoch+1}/{EPOCHS}"):
            optimizer.zero_grad()
            input_ids = input_ids.to(device, non_blocking=True)
            attention_mask = attention_mask.to(device, non_blocking=True)
            labels_dev = labels.to(device, non_blocking=True)

            with torch.amp.autocast("cuda"):
                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                loss = criterion(outputs.logits, labels_dev)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            total_loss += loss.item()
            train_preds.extend(torch.argmax(outputs.logits, dim=1).cpu().numpy())
            train_targets.extend(labels.numpy())

        train_loss = total_loss / len(train_loader)
        train_acc = accuracy_score(train_targets, train_preds)

        val_loss, val_probs, val_labels = evaluate_loader(model, val_loader, criterion, device)
        t_opt, val_f1 = find_best_threshold(val_labels, val_probs)
        val_acc = accuracy_score(val_labels, (val_probs >= t_opt).astype(int))

        print(f"Epoch {epoch+1} | Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f} | Val F1 (t={t_opt:.2f}): {val_f1:.4f}")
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
            print("  --> Checkpoint terbaik disimpan!")

    history_df = pd.DataFrame(history)
    history_df.to_csv(os.path.join(RESULT_DIR, "training_history.csv"), index=False)
    plot_training_history(history_df, RESULT_DIR, "IndoBERT")

    # Evaluasi Akhir Test Set
    model.load_state_dict(torch.load(model_save_path))
    _, val_probs, val_labels = evaluate_loader(model, val_loader, criterion, device)
    best_thresh, _ = find_best_threshold(val_labels, val_probs)

    test_loss, test_probs, test_labels = evaluate_loader(model, test_loader, criterion, device)
    evaluate_and_save(test_labels, test_probs, test_loss, best_thresh, RESULT_DIR, "IndoBERT", gpu_name, cmap="Blues", line_color="darkorange")