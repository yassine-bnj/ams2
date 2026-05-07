# train_transformer.py
import os
import re
import string
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
import matplotlib.pyplot as plt
import csv
import math
from pathlib import Path

# 🔧 CONFIG (identique à GRU/LSTM pour comparaison équitable)
SEED = 42
SEQ_LEN = 20
BATCH_SIZE = 256
EPOCHS = 30
LR = 1e-3
DROPOUT = 0.2
D_MODEL = 128        # Equivalent à HIDDEN_DIM
NHEAD = 4
NUM_LAYERS = 2
DIM_FF = 256
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

# 🧹 NETTOYAGE (identique)
def clean_password(pw: str) -> str:
    pw = pw.replace("&#33;", "!").replace("&#036;", "$").replace("&amp;", "&").replace("&quot;", '"')
    pw = re.sub(r'[\\]', '', pw)
    pw = re.sub(r'[^ -~]', '', pw)
    return pw.strip() if pw else None

# 📦 DATASET
class PasswordDataset(Dataset):
    def __init__(self, passwords: list, char2idx: dict, seq_len: int = SEQ_LEN):
        self.seq_len = seq_len
        self.char2idx = char2idx
        self.data = []
        pad_idx = char2idx.get("<PAD>", 0)
        for pw in passwords:
            ids = [char2idx.get(c, pad_idx) for c in pw[:seq_len]]
            ids += [pad_idx] * max(0, seq_len - len(ids))
            self.data.append(ids)
        self.data = torch.tensor(self.data, dtype=torch.long)
    def __len__(self): return len(self.data)
    def __getitem__(self, idx):
        seq = self.data[idx]
        return seq[:-1], seq[1:]

# 🏗️ POSITIONAL ENCODING
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)
    def forward(self, x):
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)

# 🧠 TRANSFORMER CAUSAL
class TransformerPasswordModel(nn.Module):
    def __init__(self, vocab_size, d_model=D_MODEL, nhead=NHEAD, num_layers=NUM_LAYERS, dim_ff=DIM_FF, dropout=DROPOUT):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.pos_encoder = PositionalEncoding(d_model, dropout)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_ff,
            dropout=dropout, batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.fc = nn.Linear(d_model, vocab_size)
        self.d_model = d_model

    def forward(self, x):
        L = x.size(1)
        mask = torch.triu(torch.ones(L, L, device=x.device) * float('-inf'), diagonal=1)
        src = self.embedding(x) * math.sqrt(self.d_model)
        src = self.pos_encoder(src)
        out = self.transformer(src, mask=mask)
        return self.fc(out)

# 🔄 ENTRAÎNEMENT (identique à la version RNN)
def train_model(model, train_loader, val_loader, model_name="Transformer"):
    model.to(DEVICE)
    criterion = nn.CrossEntropyLoss(ignore_index=0)
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    print(f"\n🚀 Début entraînement: {model_name}")
    best_val = float('inf')
    
    for epoch in range(1, EPOCHS + 1):
        model.train()
        t_loss, t_correct, t_total = 0, 0, 0
        for x, y in train_loader:
            x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits.view(-1, logits.size(-1)), y.view(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            t_loss += loss.item()
            preds = logits.argmax(dim=-1)
            mask = y != 0
            t_correct += (preds[mask] == y[mask]).sum().item()
            t_total += mask.sum().item()
        t_loss /= len(train_loader)
        t_acc = t_correct / max(t_total, 1)

        model.eval()
        v_loss, v_correct, v_total = 0, 0, 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
                logits = model(x)
                loss = criterion(logits.view(-1, logits.size(-1)), y.view(-1))
                v_loss += loss.item()
                preds = logits.argmax(dim=-1)
                mask = y != 0
                v_correct += (preds[mask] == y[mask]).sum().item()
                v_total += mask.sum().item()
        v_loss /= len(val_loader)
        v_acc = v_correct / max(v_total, 1)
        scheduler.step()
        
        history["train_loss"].append(t_loss); history["train_acc"].append(t_acc)
        history["val_loss"].append(v_loss); history["val_acc"].append(v_acc)
        print(f"Epoch {epoch:02d}/{EPOCHS} | Train Loss: {t_loss:.4f} Acc: {t_acc:.4f} | Val Loss: {v_loss:.4f} Acc: {v_acc:.4f}")
        
        if v_loss < best_val:
            best_val = v_loss
            torch.save(model.state_dict(), "transformer_best.pth")
    return history

# 🏁 MAIN
if __name__ == "__main__":
    print("📥 Chargement...")
    with open("train.txt", "r", encoding="utf-8", errors="ignore") as f:
        raw = f.read().splitlines()
    cleaned = [p for p in (clean_password(p) for p in raw) if p is not None and 4 <= len(p) <= SEQ_LEN]
    print(f"✅ {len(cleaned)} mots de passe.")

    chars = sorted(set("".join(cleaned)))
    char2idx = {c: i+1 for i, c in enumerate(chars)}
    char2idx["<PAD>"] = 0
    vocab_size = len(char2idx)

    dataset = PasswordDataset(cleaned, char2idx, SEQ_LEN)
    train_size = int(0.9 * len(dataset))
    val_size = len(dataset) - train_size
    train_ds, val_ds = random_split(dataset, [train_size, val_size], generator=torch.Generator().manual_seed(SEED))

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)

    model = TransformerPasswordModel(vocab_size)
    h = train_model(model, train_loader, val_loader, "Transformer")
    
    # Sauvegarde historique
    with open("transformer_metrics.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["Epoch","Train Loss","Val Loss","Val Acc"])
        for i in range(EPOCHS): w.writerow([i+1, h["train_loss"][i], h["val_loss"][i], h["val_acc"][i]])
    print("\n🎉 Terminé. Poids: `transformer_best.pth` | Métriques: `transformer_metrics.csv`")