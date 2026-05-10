#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
train.py - Entraine LSTM et GRU sur le corpus complet
Usage :
    python train.py
    python train.py --epochs 50 --gen_size 10000
"""

import argparse
import os
import re
import json
import random
import time
from collections import Counter

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

# ── Arguments ──────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument('--train_file',  default='train.txt')
parser.add_argument('--output_dir',  default='results_full_version1')
parser.add_argument('--epochs',      type=int,   default=50)
parser.add_argument('--patience',    type=int,   default=5)
parser.add_argument('--hidden_dim',  type=int,   default=256)
parser.add_argument('--model', default='both', choices=['LSTM','GRU','both'], help='Modele a entrainer : LSTM, GRU, ou both')
args = parser.parse_args()

# ── Hyperparamètres ────────────────────────────────────────────────────────────
TRAIN_FILE      = args.train_file
OUTPUT_DIR      = args.output_dir
EPOCHS          = args.epochs
PATIENCE        = args.patience
EMBEDDING_DIM   = 128
HIDDEN_DIM      = args.hidden_dim
NUM_LAYERS      = 3
DROPOUT         = 0.2
BATCH_SIZE      = 128
LEARNING_RATE   = 0.001
SEQUENCE_LENGTH = 20
MIN_DELTA       = 0.001
VAL_SPLIT       = 0.1    # 10% pour la validation

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("=" * 60, flush=True)
print("  ENTRAINEMENT LSTM & GRU - CORPUS COMPLET", flush=True)
print("=" * 60, flush=True)
print(f"  Fichier       : {TRAIN_FILE}", flush=True)
print(f"  Epochs max    : {EPOCHS}  (early stopping patience={PATIENCE})", flush=True)
print(f"  Hidden dim    : {HIDDEN_DIM}", flush=True)
print(f"  Output        : {OUTPUT_DIR}/", flush=True)
print("=" * 60, flush=True)

# ── Chargement du corpus complet ───────────────────────────────────────────────
print("\nChargement du corpus...", flush=True)
with open(TRAIN_FILE, 'r', encoding='utf-8', errors='ignore') as f:
    passwords = [line.strip() for line in f if line.strip()]

print(f"  {len(passwords):,} mots de passe charges", flush=True)
print(f"  Exemples : {passwords[:3]}  ...  {passwords[-3:]}", flush=True)

# ── Vocabulaire ────────────────────────────────────────────────────────────────
class Vocab:
    def __init__(self):
        self.c2i = {'<PAD>': 0, '<START>': 1, '<END>': 2}
        self.i2c = {0: '<PAD>', 1: '<START>', 2: '<END>'}

    def build(self, pwds):
        for ch, _ in Counter(''.join(pwds)).most_common():
            if ch not in self.c2i:
                i = len(self.c2i)
                self.c2i[ch] = i
                self.i2c[i]  = ch
        print(f"  Vocabulaire : {len(self.c2i)} caracteres", flush=True)

    def encode(self, pwd):
        return [self.c2i.get(c, 0) for c in pwd]

    def decode(self, ids):
        skip = {0, 1, 2}
        return ''.join(self.i2c[i] for i in ids if i not in skip and i in self.i2c)

    def __len__(self):
        return len(self.c2i)

# ── Dataset ────────────────────────────────────────────────────────────────────
class PwdDataset(Dataset):
    def __init__(self, pwds, vocab, seq_len):
        self.data  = pwds
        self.vocab = vocab
        self.seq   = seq_len

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        enc = [1] + self.vocab.encode(self.data[idx]) + [2]
        if len(enc) > self.seq + 1:
            enc = enc[:self.seq + 1]
        else:
            enc += [0] * (self.seq + 1 - len(enc))
        return torch.tensor(enc[:-1]), torch.tensor(enc[1:])

# ── Modèles ────────────────────────────────────────────────────────────────────
class LSTMModel(nn.Module):
    def __init__(self, vs):
        super().__init__()
        self.emb  = nn.Embedding(vs, EMBEDDING_DIM, padding_idx=0)
        self.lstm = nn.LSTM(EMBEDDING_DIM, HIDDEN_DIM, NUM_LAYERS,
                            batch_first=True, dropout=DROPOUT)
        self.fc   = nn.Linear(HIDDEN_DIM, vs)
        self.drop = nn.Dropout(DROPOUT)

    def forward(self, x, h=None):
        o, h = self.lstm(self.drop(self.emb(x)), h)
        return self.fc(self.drop(o)), h

class GRUModel(nn.Module):
    def __init__(self, vs):
        super().__init__()
        self.emb = nn.Embedding(vs, EMBEDDING_DIM, padding_idx=0)
        self.gru = nn.GRU(EMBEDDING_DIM, HIDDEN_DIM, NUM_LAYERS,
                          batch_first=True, dropout=DROPOUT)
        self.fc  = nn.Linear(HIDDEN_DIM, vs)
        self.drop= nn.Dropout(DROPOUT)

    def forward(self, x, h=None):
        o, h = self.gru(self.drop(self.emb(x)), h)
        return self.fc(self.drop(o)), h

# ── Entraînement avec Early Stopping ──────────────────────────────────────────
def train_model(model, train_dl, val_dl, device, model_name):
    criterion = nn.CrossEntropyLoss(ignore_index=0)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # Scheduler : reduit le LR par 2 quand la val loss ne s'ameliore
    # plus pendant 3 epochs consecutives
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='min',
        factor=0.5,
        patience=3,
        verbose=True
    )

    train_losses      = []
    val_losses        = []
    best_val_loss     = float('inf')
    epochs_no_improve = 0
    best_epoch        = 0
    best_path         = os.path.join(OUTPUT_DIR, f'best_{model_name.lower()}.pth')
    t0                = time.time()
    n_batches         = len(train_dl)

    for ep in range(EPOCHS):

        # -- Entrainement --
        model.train()
        total = 0
        t_ep  = time.time()

        for batch_idx, (inp, tgt) in enumerate(train_dl):
            inp, tgt = inp.to(device), tgt.to(device)
            optimizer.zero_grad()
            out, _ = model(inp)
            loss = criterion(out.view(-1, out.size(-1)), tgt.view(-1))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += loss.item()

            if (batch_idx + 1) % 200 == 0:
                print(f"  Epoch {ep+1:3d}/{EPOCHS}  "
                      f"Batch {batch_idx+1:4d}/{n_batches}  "
                      f"Train Loss: {total/(batch_idx+1):.4f}", flush=True)

        avg_train = total / n_batches
        train_losses.append(avg_train)

        # -- Validation --
        model.eval()
        val_total    = 0
        correct      = 0
        total_tokens = 0
        with torch.no_grad():
            for inp, tgt in val_dl:
                inp, tgt = inp.to(device), tgt.to(device)
                out, _   = model(inp)
                val_total += criterion(out.view(-1, out.size(-1)), tgt.view(-1)).item()
                preds        = out.argmax(dim=-1)
                mask         = tgt != 0
                correct      += (preds[mask] == tgt[mask]).sum().item()
                total_tokens += mask.sum().item()

        avg_val  = val_total / len(val_dl)
        accuracy = correct / total_tokens * 100 if total_tokens > 0 else 0
        val_losses.append(avg_val)

        # Appel du scheduler : reduit le LR si val loss stagne
        scheduler.step(avg_val)
        current_lr = optimizer.param_groups[0]['lr']

        ep_time   = time.time() - t_ep
        elapsed   = time.time() - t0
        remaining = (elapsed / (ep + 1)) * (EPOCHS - ep - 1)
        gap       = avg_val - avg_train

        if gap > 0.3:
            warn = "  [!] SURAPPRENTISSAGE DETECTE"
        elif gap > 0.15:
            warn = "  [~] Ecart val/train croissant, surveiller"
        else:
            warn = ""

        print(f"  Epoch {ep+1:3d}/{EPOCHS}  "
              f"Train: {avg_train:.4f}  Val: {avg_val:.4f}  "
              f"Acc: {accuracy:.1f}%  "
              f"LR: {current_lr:.6f}  "
              f"Gap: {gap:+.4f}  "
              f"Duree: {ep_time:.0f}s  Reste: {remaining/60:.1f}min"
              f"{warn}", flush=True)

        # -- Early stopping --
        if avg_val < best_val_loss - MIN_DELTA:
            best_val_loss     = avg_val
            best_epoch        = ep + 1
            epochs_no_improve = 0
            torch.save(model.state_dict(), best_path)
            print(f"     --> Meilleur modele sauvegarde (val={avg_val:.4f}  acc={accuracy:.1f}%)", flush=True)
        else:
            epochs_no_improve += 1
            print(f"     --> Pas d'amelioration ({epochs_no_improve}/{PATIENCE})", flush=True)
            if epochs_no_improve >= PATIENCE:
                print(f"\n  [STOP] Early stopping a l'epoch {ep+1}", flush=True)
                print(f"         Meilleur epoch : {best_epoch}  val={best_val_loss:.4f}", flush=True)
                model.load_state_dict(torch.load(best_path))
                break

    total_time = time.time() - t0
    print(f"\n  Termine : {ep+1} epochs  |  Meilleur epoch : {best_epoch}  |  "
          f"Meilleure val loss : {best_val_loss:.4f}", flush=True)

    return train_losses, val_losses, total_time, best_epoch

# ── Analyse rapide ─────────────────────────────────────────────────────────────
def analyze(pwds, label):
    n = len(pwds)
    if n == 0:
        return {}
    only_digits  = sum(1 for p in pwds if p.isdigit())
    only_letters = sum(1 for p in pwds if p.isalpha())
    mixed        = sum(1 for p in pwds if re.search(r'[a-zA-Z]', p) and re.search(r'[0-9]', p))
    unique       = len(set(pwds))
    avg_len      = sum(len(p) for p in pwds) / n

    print(f"\n  Analyse [{label}]", flush=True)
    print(f"    100% Chiffres  : {only_digits:>6} ({only_digits/n*100:>5.1f}%)", flush=True)
    print(f"    100% Lettres   : {only_letters:>6} ({only_letters/n*100:>5.1f}%)", flush=True)
    print(f"    Lettres+Chiff. : {mixed:>6} ({mixed/n*100:>5.1f}%)", flush=True)
    print(f"    Unicite        : {unique:>6} ({unique/n*100:>5.1f}%)", flush=True)
    print(f"    Longueur moy.  : {avg_len:.2f}", flush=True)
    print(f"    Exemples       : {pwds[:5]}", flush=True)

    return {
        'total': n, 'unique': unique,
        'pct_unique':  round(unique/n*100, 2),
        'pct_digits':  round(only_digits/n*100, 2),
        'pct_letters': round(only_letters/n*100, 2),
        'pct_mixed':   round(mixed/n*100, 2),
        'avg_length':  round(avg_len, 2),
    }

# ══════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"\nDevice : {device}", flush=True)

# Vocabulaire
vocab = Vocab()
vocab.build(passwords)

# Split 90% train / 10% validation
random.seed(42)
random.shuffle(passwords)
split     = int(len(passwords) * (1 - VAL_SPLIT))
train_pwd = passwords[:split]
val_pwd   = passwords[split:]
print(f"\nSplit : {len(train_pwd):,} train  |  {len(val_pwd):,} validation", flush=True)

train_ds = PwdDataset(train_pwd, vocab, SEQUENCE_LENGTH)
val_ds   = PwdDataset(val_pwd,   vocab, SEQUENCE_LENGTH)
train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
val_dl   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False)

all_results = {}

# Selection du modele a entrainer
all_models = [('LSTM', LSTMModel), ('GRU', GRUModel)]
if args.model != 'both':
    all_models = [(mn, mc) for mn, mc in all_models if mn == args.model]

for model_name, ModelClass in all_models:
    print(f"\n{'=' * 60}", flush=True)
    print(f"  ENTRAINEMENT {model_name}", flush=True)
    print(f"{'=' * 60}", flush=True)

    model     = ModelClass(len(vocab)).to(device)
    nb_params = sum(p.numel() for p in model.parameters())
    print(f"  Parametres : {nb_params:,}", flush=True)

    train_losses, val_losses, train_time, best_epoch = train_model(
        model, train_dl, val_dl, device, model_name
    )

    # Sauvegarde modèle final
    model_path = os.path.join(OUTPUT_DIR, f'{model_name.lower()}.pth')
    torch.save({
        'state':         model.state_dict(),
        'vocab':         vocab,
        'model':         model_name,
        'best_epoch':    best_epoch,
        'best_val_loss': min(val_losses),
    }, model_path)
    print(f"\n  Modele sauvegarde : {model_path}", flush=True)
    print(f"  Temps total       : {train_time/60:.1f} min", flush=True)



    all_results[model_name] = {
        'train_losses':     train_losses,
        'val_losses':       val_losses,
        'train_time_min':   round(train_time / 60, 1),
        'best_epoch':       best_epoch,
        'best_val_loss':    round(min(val_losses), 4),
        'final_train_loss': round(train_losses[-1], 4),
        # 'stats':            stats,
    }

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Phase 2 : Modèles LSTM et GRU - VERSION OPTIMISÉE
Accuracy cible : 45-50%
"""














