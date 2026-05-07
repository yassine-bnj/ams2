import sys
import os
import time
import random

# 1. FORCE L'AFFICHAGE IMMÉDIAT (Anti-buffering)
print("--- [DEBUG] INITIALISATION DU SCRIPT ---", flush=True)

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import numpy as np

def print_flush(*args, **kwargs):
    print(*args, **kwargs, flush=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print_flush(f'--- DEVICE DÉTECTÉ : {device} ---')

# --- CONFIGURATION ---
TRAIN_FILE = 'train.txt'
EPOCHS = 100       
BATCH_SIZE = 256   
SEQ_LEN = 15       
HIDDEN_DIM = 512   
NUM_LAYERS = 3     
EMBED_DIM = 256    

# ==========================================
# DATA & VOCAB
# ==========================================

class Vocab:
    def __init__(self, pwds):
        self.c2i = {'<PAD>': 0, '<START>': 1, '<END>': 2}
        all_chars = set()
        for p in pwds:
            for char in p: all_chars.add(char)
        chars = sorted(list(all_chars))
        for c in chars:
            if c not in self.c2i: self.c2i[c] = len(self.c2i)
        self.i2c = {i: c for c, i in self.c2i.items()}
        self.vs = len(self.c2i)

class PwdDataset(Dataset):
    def __init__(self, pwds, vocab, seq_len):
        self.pwds = pwds
        self.vocab = vocab
        self.seq_len = seq_len
    def __len__(self): return len(self.pwds)
    def __getitem__(self, idx):
        encoded = [1] + [self.vocab.c2i.get(c, 0) for c in self.pwds[idx]] + [2]
        if len(encoded) < self.seq_len + 1:
            encoded += [0] * (self.seq_len + 1 - len(encoded))
        else: encoded = encoded[:self.seq_len + 1]
        return torch.tensor(encoded[:-1]), torch.tensor(encoded[1:])

# ==========================================
# ARCHITECTURE
# ==========================================

class PwdRNN(nn.Module):
    def __init__(self, vs, model_type='LSTM'):
        super().__init__()
        self.model_type = model_type
        self.emb = nn.Embedding(vs, EMBED_DIM, padding_idx=0)
        if model_type == 'LSTM':
            self.rnn = nn.LSTM(EMBED_DIM, HIDDEN_DIM, num_layers=NUM_LAYERS, batch_first=True, dropout=0.3)
        else:
            self.rnn = nn.GRU(EMBED_DIM, HIDDEN_DIM, num_layers=NUM_LAYERS, batch_first=True, dropout=0.3)
        self.fc = nn.Linear(HIDDEN_DIM, vs)

    def forward(self, x, h=None):
        x = self.emb(x)
        out, h = self.rnn(x, h)
        return self.fc(out), h

# ==========================================
# MOTEUR D'ENTRAÎNEMENT
# ==========================================

def train_model(m_type, loader, vocab):
    print_flush(f"\n🚀 Démarrage Entraînement : {m_type}")
    model = PwdRNN(vocab.vs, model_type=m_type).to(device)
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=2, verbose=True)
    criterion = nn.CrossEntropyLoss(ignore_index=0)
    
    min_loss = float('inf') # Initialisé à l'intérieur de la fonction
    
    for epoch in range(EPOCHS):
        model.train()
        total_loss, c_real, t_real, c_pad, t_pad = 0, 0, 0, 0, 0
        t0 = time.time()
        
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits, _ = model(x)
            loss = criterion(logits.transpose(1, 2), y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            
            total_loss += loss.item()
            preds = logits.argmax(-1)
            
            # Acc Réelle
            mask = (y != 0)
            c_real += (preds[mask] == y[mask]).sum().item()
            t_real += mask.sum().item()
            
            # Acc Pad
            c_pad += (preds == y).sum().item()
            t_pad += y.numel()

        avg_loss = total_loss / len(loader)
        acc_real = (c_real / t_real) * 100
        acc_pad = (c_pad / t_pad) * 100
        
        print_flush(f"[{m_type}] Ep {epoch+1:3d} | Loss: {avg_loss:.4f} | Acc_Reel: {acc_real:.2f}% | Acc_Pad: {acc_pad:.2f}% | LR: {optimizer.param_groups[0]['lr']:.6f}")
        
        scheduler.step(avg_loss)
        
        if avg_loss < min_loss:
            min_loss = avg_loss
            torch.save(model.state_dict(), f"best_{m_type.lower()}.pt")
            
    return model

# ==========================================
# EXECUTION
# ==========================================

if __name__ == "__main__":
    print_flush("Chargement du fichier train.txt...")
    if not os.path.exists(TRAIN_FILE):
        print_flush(f"ERREUR : {TRAIN_FILE} introuvable dans {os.getcwd()}")
        sys.exit(1)

    with open(TRAIN_FILE, 'r', encoding='utf-8', errors='ignore') as f:
        lines = [l.strip() for l in f if l.strip()]
    
    print_flush(f"{len(lines)} lignes chargées. Préparation du vocabulaire...")
    random.shuffle(lines)
    
    vocab = Vocab(lines)
    print_flush(f"Vocabulaire prêt : {vocab.vs} caractères.")

    loader = DataLoader(PwdDataset(lines, vocab, SEQ_LEN), batch_size=BATCH_SIZE, shuffle=True)

    for arch in ['GRU', 'LSTM']:
        train_model(arch, loader, vocab)