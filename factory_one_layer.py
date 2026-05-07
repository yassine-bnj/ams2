import sys
import os
import time
import random
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import numpy as np

def print_flush(*args, **kwargs):
    print(*args, **kwargs, flush=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print_flush(f'--- MODE MONO-COUCHE (NUM_LAYERS=1) ---')

# --- CONFIGURATION "AMIS" ---
# 20790
# TRAIN_FILE = 'train.txt'
# EPOCHS = 100       
# BATCH_SIZE = 256   
# SEQ_LEN = 15       
# HIDDEN_DIM = 512   
# NUM_LAYERS = 1     # Passage à une seule couche
# EMBED_DIM = 256  
# 20791
TRAIN_FILE = 'train.txt'
EPOCHS = 100       
BATCH_SIZE = 128   
SEQ_LEN = 10       
HIDDEN_DIM = 256   
NUM_LAYERS = 1     # Passage à une seule couche
EMBED_DIM = 128 

# ==========================================
# DATA & MODEL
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

class PwdRNN(nn.Module):
    def __init__(self, vs, model_type='LSTM'):
        super().__init__()
        self.emb = nn.Embedding(vs, EMBED_DIM, padding_idx=0)
        # Une seule couche ici
        if model_type == 'LSTM':
            self.rnn = nn.LSTM(EMBED_DIM, HIDDEN_DIM, num_layers=1, batch_first=True)
        else:
            self.rnn = nn.GRU(EMBED_DIM, HIDDEN_DIM, num_layers=1, batch_first=True)
        self.fc = nn.Linear(HIDDEN_DIM, vs)

    def forward(self, x, h=None):
        x = self.emb(x)
        out, h = self.rnn(x, h)
        return self.fc(out), h

# ==========================================
# TRAINING
# ==========================================

def train():
    with open(TRAIN_FILE, 'r', encoding='utf-8', errors='ignore') as f:
        lines = [l.strip() for l in f if l.strip()]
    random.shuffle(lines)
    vocab = Vocab(lines)
    loader = DataLoader(PwdDataset(lines, vocab, SEQ_LEN), batch_size=BATCH_SIZE, shuffle=True)

    for m_type in ['LSTM', 'GRU']:
        print_flush(f"\n🚀 Entraînement {m_type} (1 Layer)...")
        model = PwdRNN(vocab.vs, model_type=m_type).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
        # Scheduler très important pour descendre à 1.6 de Loss
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=2, verbose=True)
        criterion = nn.CrossEntropyLoss(ignore_index=0)

        for epoch in range(EPOCHS):
            model.train()
            total_loss, c_real, t_real, c_pad, t_pad = 0, 0, 0, 0, 0
            
            for x, y in loader:
                x, y = x.to(device), y.to(device)
                optimizer.zero_grad()
                logits, _ = model(x)
                loss = criterion(logits.transpose(1, 2), y)
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item()
                preds = logits.argmax(-1)
                
                # Accuracy Réelle (Celle qui compte)
                mask = (y != 0)
                c_real += (preds[mask] == y[mask]).sum().item()
                t_real += mask.sum().item()
                
                # Accuracy avec Padding (La "trompeuse")
                c_pad += (preds == y).sum().item()
                t_pad += y.numel()

            avg_loss = total_loss / len(loader)
            print_flush(f"[{m_type}] Ep {epoch+1:2d} | Loss: {avg_loss:.4f} | Acc_Réelle: {(c_real/t_real)*100:.2f}% | Acc_Pad: {(c_pad/t_pad)*100:.2f}%")
            
            scheduler.step(avg_loss)

if __name__ == "__main__":
    train()