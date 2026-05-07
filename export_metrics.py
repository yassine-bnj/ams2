# export_metrics.py
import torch
import torch.nn as nn
import torch.utils.data as data
import re
import math
import csv
from pathlib import Path

# 🔧 CONFIGURATION (DOIT MATCHER EXACTEMENT TES SCRIPTS D'ENTRAÎNEMENT)
SEQ_LEN = 20
BATCH_SIZE = 256
EMBED_DIM = 128
HIDDEN_DIM = 256
NUM_LAYERS = 2
DROPOUT_RNN = 0.3
D_MODEL = 128
NHEAD = 4
DIM_FF = 256
DROPOUT_TRANS = 0.2
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 🧹 NETTOYAGE (Identique à l'entraînement pour garantir la cohérence du vocabulaire)
def clean_password(pw: str) -> str:
    pw = pw.replace("&#33;", "!").replace("&#036;", "$").replace("&amp;", "&").replace("&quot;", '"')
    pw = re.sub(r'[\\]', '', pw)
    pw = re.sub(r'[^ -~]', '', pw)  # ASCII imprimables uniquement
    return pw.strip() if pw else None

# 📦 DATASET
class PasswordDataset(data.Dataset):
    def __init__(self, passwords: list, char2idx: dict, seq_len: int = SEQ_LEN):
        self.char2idx = char2idx
        self.data = []
        pad_idx = char2idx.get("<PAD>", 0)
        for pw in passwords:
            ids = [char2idx.get(c, pad_idx) for c in pw[:seq_len]]
            ids += [pad_idx] * max(0, seq_len - len(ids))
            self.data.append(torch.tensor(ids, dtype=torch.long))
    def __len__(self): return len(self.data)
    def __getitem__(self, idx):
        seq = self.data[idx]
        return seq[:-1], seq[1:]  # (Input, Target)

# 🏗️ MODÈLES (Architectures exactes utilisées pour l'entraînement)
class RNNModel(nn.Module):
    def __init__(self, vocab_size, rnn_type="LSTM"):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, EMBED_DIM, padding_idx=0)
        if rnn_type.upper() == "GRU":
            self.rnn = nn.GRU(EMBED_DIM, HIDDEN_DIM, NUM_LAYERS, batch_first=True, dropout=DROPOUT_RNN)
        else:
            self.rnn = nn.LSTM(EMBED_DIM, HIDDEN_DIM, NUM_LAYERS, batch_first=True, dropout=DROPOUT_RNN)
        self.fc = nn.Linear(HIDDEN_DIM, vocab_size)
    def forward(self, x):
        out, _ = self.rnn(self.embedding(x))
        return self.fc(out)

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))
    def forward(self, x):
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)

class TransformerModel(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, D_MODEL, padding_idx=0)
        self.pos_encoder = PositionalEncoding(D_MODEL, DROPOUT_TRANS)
        encoder_layer = nn.TransformerEncoderLayer(d_model=D_MODEL, nhead=NHEAD, dim_feedforward=DIM_FF, dropout=DROPOUT_TRANS, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=NUM_LAYERS)
        self.fc = nn.Linear(D_MODEL, vocab_size)
    def forward(self, x):
        L = x.size(1)
        mask = torch.triu(torch.ones(L, L, device=x.device) * float('-inf'), diagonal=1)
        src = self.embedding(x) * math.sqrt(D_MODEL)
        out = self.transformer(self.pos_encoder(src), mask=mask)
        return self.fc(out)

# 📐 CALCUL DES MÉTRIQUES (Loss + Top-K)
def compute_metrics(model, loader, vocab_size):
    model.eval()
    criterion = nn.CrossEntropyLoss(ignore_index=0, reduction='sum')
    total_loss = 0.0
    top_correct = {1: 0, 3: 0, 5: 0}
    total_tokens = 0

    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            logits = model(x)  # (B, L, V)

            # 1. Loss (moyenne sur les tokens non-PAD)
            loss = criterion(logits.view(-1, vocab_size), y.view(-1))
            total_loss += loss.item()
            total_tokens += (y != 0).sum().item()

            # 2. Top-K Accuracy (uniquement sur les tokens non-PAD)
            mask = (y != 0)
            flat_logits = logits.view(-1, vocab_size)
            flat_y = y.view(-1)
            flat_mask = mask.view(-1)

            # On calcule le Top-5 une seule fois, puis on slice pour k=1 et k=3
            _, topk_indices = flat_logits.topk(5, dim=-1)  # (N, 5)
            for k in [1, 3, 5]:
                correct = (topk_indices[:, :k] == flat_y.unsqueeze(1)).any(dim=1)
                top_correct[k] += (correct & flat_mask).sum().item()

    avg_loss = total_loss / max(total_tokens, 1)
    accuracies = {k: top_correct[k] / max(total_tokens, 1) for k in [1, 3, 5]}
    return avg_loss, accuracies

# 🏁 MAIN
if __name__ == "__main__":
    print("📥 Reconstruction du vocabulaire (depuis train.txt)...")
    with open("train.txt", "r", encoding="utf-8", errors="ignore") as f:
        raw_train = f.read().splitlines()
    cleaned_train = [p for p in (clean_password(p) for p in raw_train) if p is not None and 4 <= len(p) <= SEQ_LEN]

    chars = sorted(set("".join(cleaned_train)))
    char2idx = {c: i+1 for i, c in enumerate(chars)}
    char2idx["<PAD>"] = 0
    vocab_size = len(char2idx)
    print(f"✅ Vocabulaire: {vocab_size} caractères")

    print("📥 Chargement des données d'évaluation (eval.txt)...")
    with open("eval.txt", "r", encoding="utf-8", errors="ignore") as f:
        raw_eval = f.read().splitlines()
    cleaned_eval = [p for p in (clean_password(p) for p in raw_eval) if p is not None and 4 <= len(p) <= SEQ_LEN]
    print(f"✅ {len(cleaned_eval)} mots de passe nettoyés pour l'évaluation.")

    eval_ds = PasswordDataset(cleaned_eval, char2idx, SEQ_LEN)
    eval_loader = data.DataLoader(eval_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)

    # Initialisation des modèles
    models = {
        "GRU": RNNModel(vocab_size, "GRU"),
        "LSTM": RNNModel(vocab_size, "LSTM"),
        "Transformer": TransformerModel(vocab_size)
    }

    results = {}
    print("\n🔍 Calcul des métriques...")
    for name, model in models.items():
        weight_path = f"{name.lower()}_best.pth"
        if Path(weight_path).exists():
            model.load_state_dict(torch.load(weight_path, map_location=DEVICE))
            print(f"📦 Poids chargés: {weight_path}")
        else:
            print(f"⚠️ {weight_path} introuvable. Évaluation avec poids aléatoires.")
        model.to(DEVICE)

        loss, acc = compute_metrics(model, eval_loader, vocab_size)
        results[name] = {"Loss": loss, "Top-1": acc[1], "Top-3": acc[3], "Top-5": acc[5]}
        print(f"✅ {name}: Loss={loss:.4f} | Top-1={acc[1]:.2%} | Top-3={acc[3]:.2%} | Top-5={acc[5]:.2%}")

    # 📤 Export CSV
    with open("final_metrics.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Modèle", "Val Loss", "Top-1 Accuracy", "Top-3 Accuracy", "Top-5 Accuracy"])
        for name, m in results.items():
            writer.writerow([name, f"{m['Loss']:.4f}", f"{m['Top-1']:.4f}", f"{m['Top-3']:.4f}", f"{m['Top-5']:.4f}"])
    print("\n📄 Métriques exportées: `final_metrics.csv`")

    # 📊 Tableau LaTeX prêt pour ton mémoire
    print("\n📋 Tableau LaTeX pour ta soutenance/mémoire :")
    print(r"\begin{table}[h]")
    print(r"\centering")
    print(r"\caption{Comparaison des métriques d'évaluation sur l'ensemble de test}")
    print(r"\begin{tabular}{lcccc}")
    print(r"\toprule")
    print(r"\textbf{Modèle} & \textbf{Loss} & \textbf{Top-1 (\%)} & \textbf{Top-3 (\%)} & \textbf{Top-5 (\%)} \\")
    print(r"\midrule")
    for name, m in results.items():
        print(f"{name} & {m['Loss']:.4f} & {m['Top-1']*100:.2f} & {m['Top-3']*100:.2f} & {m['Top-5']*100:.2f} \\\\")
    print(r"\bottomrule")
    print(r"\end{tabular}")
    print(r"\end{table}")