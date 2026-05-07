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

# 🔧 CONFIGURATION
SEED = 42
SEQ_LEN = 20
BATCH_SIZE = 256
EPOCHS = 30
LR = 1e-3
HIDDEN_DIM = 256
NUM_LAYERS = 2
DROPOUT = 0.3
EMBED_DIM = 128
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

# 🧹 NETTOYAGE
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

# 🏗️ MODÈLE UNIFIÉ
class RNNPasswordModel(nn.Module):
    def __init__(self, vocab_size: int, rnn_type: str = "LSTM"):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, EMBED_DIM, padding_idx=0)
        if rnn_type.upper() == "GRU":
            self.rnn = nn.GRU(EMBED_DIM, HIDDEN_DIM, NUM_LAYERS, batch_first=True, dropout=DROPOUT)
        else:
            self.rnn = nn.LSTM(EMBED_DIM, HIDDEN_DIM, NUM_LAYERS, batch_first=True, dropout=DROPOUT)
        self.dropout = nn.Dropout(DROPOUT)
        self.fc = nn.Linear(HIDDEN_DIM, vocab_size)
    def forward(self, x):
        emb = self.dropout(self.embedding(x))
        out, _ = self.rnn(emb)
        out = self.dropout(out)
        return self.fc(out)

# 🔄 ENTRAÎNEMENT + MÉTRIQUES AVANCÉES
def train_and_evaluate(model, train_loader, val_loader, model_name: str):
    model.to(DEVICE)
    criterion = nn.CrossEntropyLoss(ignore_index=0)
    optimizer = optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, verbose=True)
    
    history = {
        "train_loss": [], "train_acc": [],
        "val_loss": [], "val_acc": [], "val_top3_acc": [], "val_ppl": [], "val_guesswork": []
    }
    print(f"\n🚀 Début entraînement: {model_name}")
    best_val_loss = float('inf')
    
    for epoch in range(1, EPOCHS + 1):
        # --- TRAIN ---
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

        # --- VAL (avec Top-3, Perplexité, Guesswork) ---
        model.eval()
        v_loss, v_correct, v_total = 0, 0, 0
        v_top3_correct, v_top3_total = 0, 0
        v_seq_log_probs, v_seq_count = 0, 0  # Pour le Guesswork
        
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
                logits = model(x)  # (B, L, V)
                
                # Loss & Acc classique
                loss = criterion(logits.view(-1, logits.size(-1)), y.view(-1))
                v_loss += loss.item()
                preds = logits.argmax(dim=-1)
                mask = y != 0
                v_correct += (preds[mask] == y[mask]).sum().item()
                v_total += mask.sum().item()
                
                # Top-3 Accuracy
                top3 = logits.topk(3, dim=-1).indices  # (B, L, 3)
                top3_hit = (top3 == y.unsqueeze(-1)).any(dim=-1)
                v_top3_correct += (top3_hit[mask]).sum().item()
                v_top3_total += mask.sum().item()
                
                # Guesswork (log2(1/P(séquence)))
                probs = torch.softmax(logits, dim=-1)
                true_probs = probs.gather(2, y.unsqueeze(-1)).squeeze(-1)
                true_probs = true_probs.masked_fill(~mask, 1.0)  # Ignore <PAD>
                seq_log_prob = torch.log(true_probs + 1e-9).sum(dim=1)
                v_seq_log_probs += seq_log_prob.sum().item()
                v_seq_count += y.size(0)
                
        v_loss /= len(val_loader)
        v_acc = v_correct / max(v_total, 1)
        v_top3_acc = v_top3_correct / max(v_top3_total, 1)
        v_perplexity = math.exp(v_loss)
        avg_log_prob = v_seq_log_probs / max(v_seq_count, 1)
        v_guesswork = -avg_log_prob / math.log(2)  # Conversion ln -> log2
        
        scheduler.step(v_loss)
        history["train_loss"].append(t_loss); history["train_acc"].append(t_acc)
        history["val_loss"].append(v_loss); history["val_acc"].append(v_acc)
        history["val_top3_acc"].append(v_top3_acc)
        history["val_ppl"].append(v_perplexity)
        history["val_guesswork"].append(v_guesswork)
        
        print(f"Epoch {epoch:02d} | Val Loss: {v_loss:.4f} Acc: {v_acc:.4f} Top-3: {v_top3_acc:.4f} PPL: {v_perplexity:.2f} Guesswork: {v_guesswork:.2f} bits")
        
        if v_loss < best_val_loss:
            best_val_loss = v_loss
            torch.save(model.state_dict(), f"{model_name.lower()}_best.pth")
    return history

# 📊 VISUALISATION & EXPORT
def export_results(histories, names):
    # Courbes
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    metrics = [("val_loss", "Loss (Validation)"), ("val_acc", "Accuracy (Validation)"),
               ("val_top3_acc", "Top-3 Accuracy"), ("val_ppl", "Perplexité")]
    for idx, (key, title) in enumerate(metrics):
        ax = axes.flatten()[idx]
        for name, hist in zip(names, histories):
            ax.plot(hist[key], label=name)
        ax.set_title(title)
        ax.legend(); ax.grid(True); ax.set_xlabel("Époque")
    plt.tight_layout()
    plt.savefig("gru_lstm_metrics.png", dpi=150)
    plt.close()

    # CSV
    with open("training_metrics_extended.csv", "w", newline="") as f:
        writer = csv.writer(f)
        header = ["Epoch"]
        for n in names:
            header += [f"{n}_{k}" for k in ["loss", "acc", "top3", "ppl", "guesswork"]]
        writer.writerow(header)
        for i in range(EPOCHS):
            row = [i+1]
            for hist in histories:
                row += [hist["val_loss"][i], hist["val_acc"][i], hist["val_top3_acc"][i], 
                        hist["val_ppl"][i], hist["val_guesswork"][i]]
            writer.writerow(row)

    # Tableau LaTeX final
    print("\n📋 Tableau LaTeX pour ton mémoire (dernière époque) :")
    print(r"\begin{table}[h]")
    print(r"\centering")
    print(r"\caption{Métriques de performance des modèles RNN}")
    print(r"\begin{tabular}{lccccc}")
    print(r"\toprule")
    print(r"\textbf{Modèle} & \textbf{Acc (\%)} & \textbf{Top-3 (\%)} & \textbf{Perplexité} & \textbf{Guesswork (bits)} & \textbf{Val Loss} \\")
    print(r"\midrule")
    for name, hist in zip(names, histories):
        acc = hist["val_acc"][-1]*100
        top3 = hist["val_top3_acc"][-1]*100
        ppl = hist["val_ppl"][-1]
        gw = hist["val_guesswork"][-1]
        loss = hist["val_loss"][-1]
        print(f"{name} & {acc:.2f} & {top3:.2f} & {ppl:.2f} & {gw:.2f} & {loss:.4f} \\\\")
    print(r"\bottomrule")
    print(r"\end{tabular}")
    print(r"\end{table}")

# 🏁 MAIN
if __name__ == "__main__":
    print("📥 Chargement et nettoyage...")
    train_path = Path("train.txt")
    with open(train_path, "r", encoding="utf-8", errors="ignore") as f:
        raw = f.read().splitlines()
    cleaned = [p for p in (clean_password(p) for p in raw) if p is not None and 4 <= len(p) <= SEQ_LEN]
    print(f"✅ {len(cleaned)} mots de passe nettoyés.")

    chars = sorted(set("".join(cleaned)))
    char2idx = {c: i+1 for i, c in enumerate(chars)}
    char2idx["<PAD>"] = 0
    vocab_size = len(char2idx)

    dataset = PasswordDataset(cleaned, char2idx, SEQ_LEN)
    # Calcul robuste du split (garantit train_size + val_size == len(dataset))
    train_size = int(0.9 * len(dataset))
    val_size = len(dataset) - train_size  

    train_ds, val_ds = random_split(dataset, [train_size, val_size], 
                                generator=torch.Generator().manual_seed(SEED))
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)

    models = {"GRU": RNNPasswordModel(vocab_size, "GRU"), "LSTM": RNNPasswordModel(vocab_size, "LSTM")}
    histories = []
    for name, model in models.items():
        print(f"\n{'='*40}")
        h = train_and_evaluate(model, train_loader, val_loader, name)
        histories.append(h)

    export_results(histories, ["GRU", "LSTM"])
    print("\n🎉 Terminé. Modèles, graphiques et CSV sauvegardés.")