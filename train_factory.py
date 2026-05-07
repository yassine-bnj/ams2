# import argparse
# import os
# import random
# import time
# import torch
# import torch.nn as nn
# from torch.utils.data import Dataset, DataLoader
# import numpy as np

# # --- CONFIGURATION ---
# # (Gardons les mêmes paramètres que précédemment)
# TRAIN_FILE = 'train.txt'
# SEQ_LEN = 15
# BATCH_SIZE = 512
# HIDDEN_DIM = 256
# EMBED_DIM = 128
# LR = 0.001
# DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# # --- VOCABULAIRE & DATASET ---
# # (Identiques à la version précédente)
# class Vocab:
#     def __init__(self, pwds):
#         self.c2i = {'<PAD>': 0, '<START>': 1, '<END>': 2, '<UNK>': 3}
#         chars = sorted(list(set("".join(pwds))))
#         for c in chars: self.c2i[c] = len(self.c2i)
#         self.i2c = {i: c for c, i in self.c2i.items()}
#         self.vs = len(self.c2i)

# class PwdDataset(Dataset):
#     def __init__(self, pwds, vocab):
#         self.pwds = pwds
#         self.vocab = vocab
#     def __len__(self): return len(self.pwds)
#     def __getitem__(self, idx):
#         tokens = [1] + [self.vocab.c2i.get(c, 3) for c in self.pwds[idx]] + [2]
#         if len(tokens) < SEQ_LEN + 1: tokens += [0] * (SEQ_LEN + 1 - len(tokens))
#         else: tokens = tokens[:SEQ_LEN + 1]
#         return torch.tensor(tokens[:-1]), torch.tensor(tokens[1:])

# class PwdModel(nn.Module):
#     def __init__(self, vs, m_type):
#         super().__init__()
#         self.emb = nn.Embedding(vs, EMBED_DIM, padding_idx=0)
#         self.rnn = nn.GRU(EMBED_DIM, HIDDEN_DIM, num_layers=2, batch_first=True, dropout=0.3)
#         self.fc = nn.Linear(HIDDEN_DIM, vs)
#     def forward(self, x, h=None):
#         x = self.emb(x)
#         out, h = self.rnn(x, h)
#         return self.fc(out), h

# # --- FONCTION D'ENTRAÎNEMENT AVEC PROGRESSION ---
# def train(model_type, epochs=10):
#     with open(TRAIN_FILE, 'r', encoding='utf-8', errors='ignore') as f:
#         pwds = [l.strip() for l in f if l.strip()]
    
#     random.shuffle(pwds)
#     vocab = Vocab(pwds)
#     loader = DataLoader(PwdDataset(pwds, vocab), batch_size=BATCH_SIZE, shuffle=True)
    
#     model = PwdModel(vocab.vs, model_type).to(DEVICE)
#     optimizer = torch.optim.Adam(model.parameters(), lr=LR)
#     criterion = nn.CrossEntropyLoss(ignore_index=0)

#     print(f"\n🚀 Démarrage Entraînement {model_type}")
#     print(f"Détails : {len(pwds):,} mots de passe | {len(loader)} batches par époque")
    
#     for epoch in range(epochs):
#         model.train()
#         total_loss = 0
#         start_epoch = time.time()
        
#         for batch_idx, (x, y) in enumerate(loader):
#             x, y = x.to(DEVICE), y.to(DEVICE)
#             optimizer.zero_grad()
#             logits, _ = model(x)
#             loss = criterion(logits.transpose(1, 2), y)
#             loss.backward()
#             optimizer.step()
            
#             total_loss += loss.item()

#             # --- PROGRESS PRINT : Toutes les 100 itérations ---
#             if (batch_idx + 1) % 100 == 0 or (batch_idx + 1) == len(loader):
#                 pct = (batch_idx + 1) / len(loader) * 100
#                 print(f"  Epoch {epoch+1:2d} | Prog: {pct:5.1f}% | Batch {batch_idx+1:4d}/{len(loader)} | Loss: {loss.item():.4f}")

#         # Résumé de l'époque
#         epoch_time = time.time() - start_epoch
#         avg_loss = total_loss / len(loader)
#         print(f"✅ FIN EPOCH {epoch+1} | Loss Moyenne: {avg_loss:.4f} | Temps: {epoch_time:.1f}s\n")

#     return model, vocab

# # --- FONCTION DE GÉNÉRATION AVEC PROGRESSION ---
# def generate_passwords(model, vocab, count, filename):
#     print(f"✍️ Génération de {count:,} mots de passe dans {filename}...")
#     model.eval()
#     results = []
#     t_start = time.time()
    
#     # Définit le palier pour afficher le progrès (tous les 10%)
#     log_step = max(1, count // 10)

#     with torch.no_grad():
#         for i in range(count):
#             input_seq = torch.tensor([[1]]).to(DEVICE) # <START>
#             h = None
#             pwd = ""
#             for _ in range(20):
#                 logits, h = model(input_seq, h)
#                 probs = torch.softmax(logits[:, -1, :] / 0.8, dim=-1).cpu().numpy()[0]
#                 idx = np.random.choice(len(vocab.c2i), p=probs)
#                 if idx == 2: break # <END>
#                 char = vocab.i2c[idx]
#                 if char not in ['<PAD>', '<START>', '<END>', '<UNK>']: pwd += char
#                 input_seq = torch.tensor([[idx]]).to(DEVICE)
            
#             results.append(pwd)

#             # --- PROGRESS PRINT : Tous les 10% ---
#             if (i + 1) % log_step == 0:
#                 elapsed = time.time() - t_start
#                 pct = (i + 1) / count * 100
#                 print(f"  Génération : {pct:3.0f}% complété... ({i+1}/{count}) | Temps écoulé: {elapsed:.1f}s")

#     with open(filename, 'w', encoding='utf-8') as f:
#         f.write("\n".join(results))
#     print(f"✨ Fichier {filename} terminé en {time.time()-t_start:.1f}s\n")

# # --- EXECUTION ---
# if __name__ == "__main__":
#     # 1. Entraînement
#     model_gru, vocab = train("GRU", epochs=10)
    
#     # 2. Génération des runs
#     generate_passwords(model_gru, vocab, 10000, "10k.txt")
#     generate_passwords(model_gru, vocab, 100000, "100k.txt")
#     generate_passwords(model_gru, vocab, 1000000, "1M.txt")

import os
import time
import random
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from argparse import ArgumentParser
import numpy as np
import sys

# --- Configuration du Device ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f'Using device: {device}')

# ==========================================
# PHASE 1 : ANALYSE & VOCABULAIRE
# ==========================================

class Vocab:
    def __init__(self):
        # On s'inspire de ton code avec START, END (EOS) et PAD
        self.c2i = {'<PAD>': 0, '<START>': 1, '<END>': 2, '<UNK>': 3}
        self.i2c = {0: '<PAD>', 1: '<START>', 2: '<END>', 3: '<UNK>'}

    def build(self, pwds):
        all_chars = sorted(list(set("".join(pwds))))
        for char in all_chars:
            if char not in self.c2i:
                idx = len(self.c2i)
                self.c2i[char] = idx
                self.i2c[idx] = char
        print(f'Vocabulaire construit : {len(self.c2i)} caractères uniques.')

    def encode(self, pwd):
        return [self.c2i.get(c, 3) for c in pwd]

    def decode(self, ids):
        return "".join([self.i2c.get(i, '') for i in ids if i > 2])

# Dataset adapté pour le batch processing (plus rapide sur GPU)
class PwdDataset(Dataset):
    def __init__(self, pwds, vocab, seq_len):
        self.pwds = pwds
        self.vocab = vocab
        self.seq_len = seq_len

    def __len__(self):
        return len(self.pwds)

    def __getitem__(self, idx):
        # Format: <START> password <END>
        encoded = [1] + self.vocab.encode(self.pwds[idx]) + [2]
        if len(encoded) < self.seq_len + 1:
            encoded += [0] * (self.seq_len + 1 - len(encoded))
        else:
            encoded = encoded[:self.seq_len + 1]
        return torch.tensor(encoded[:-1]), torch.tensor(encoded[1:])

# ==========================================
# PHASE 2 : SYSTÈME NEURONAL (LSTM/GRU)
# ==========================================

class PasswordRNN(nn.Module):
    def __init__(self, vocab_size, hidden_size, n_layers, model_type='GRU'):
        super(PasswordRNN, self).__init__()
        self.model_type = model_type
        self.hidden_size = hidden_size
        self.n_layers = n_layers
        
        self.embedding = nn.Embedding(vocab_size, 128, padding_idx=0)
        
        if model_type == 'LSTM':
            self.rnn = nn.LSTM(128, hidden_size, n_layers, batch_first=True, dropout=0.2)
        else:
            self.rnn = nn.GRU(128, hidden_size, n_layers, batch_first=True, dropout=0.2)
            
        self.fc = nn.Linear(hidden_size, vocab_size)

    def forward(self, x, hidden=None):
        x = self.embedding(x)
        out, hidden = self.rnn(x, hidden)
        out = self.fc(out)
        return out, hidden

# ==========================================
# FONCTION D'ENTRAÎNEMENT (Avec Progress Bar)
# ==========================================

def train_model(model, loader, epochs, lr):
    model.to(device)
    criterion = nn.CrossEntropyLoss(ignore_index=0)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    
    print(f"\n--- Début Entraînement {model.model_type} ---")
    start_time = time.time()

    for epoch in range(epochs):
        model.train()
        total_loss = 0
        correct = 0
        total_tokens = 0
        
        for batch_idx, (inp, tgt) in enumerate(loader):
            inp, tgt = inp.to(device), tgt.to(device)
            
            optimizer.zero_grad()
            output, _ = model(inp)
            
            loss = criterion(output.transpose(1, 2), tgt)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            
            # Calcul Accuracy (en ignorant le padding)
            preds = output.argmax(-1)
            mask = (tgt != 0)
            correct += (preds[mask] == tgt[mask]).sum().item()
            total_tokens += mask.sum().item()

            # Progress Bar simplifiée pour SLURM
            if (batch_idx + 1) % 100 == 0:
                print(f"Epoch {epoch+1}/{epochs} [{batch_idx+1}/{len(loader)}] | Loss: {loss.item():.4f} | Acc: {(correct/total_tokens)*100:.1f}%", end='\r')

        avg_loss = total_loss / len(loader)
        accuracy = (correct / total_tokens) * 100
        print(f"\n✅ Epoch {epoch+1} Terminée | Loss Moy: {avg_loss:.4f} | Accuracy: {accuracy:.2f}% | Temps: {time.time()-start_time:.1f}s")

# ==========================================
# PHASE 3 : GÉNÉRATION (Inspirée de sample())
# ==========================================

def sample_passwords(model, vocab, count, filename, max_len=15):
    print(f"\n✍️ Génération de {count:,} mots de passe dans {filename}...")
    model.eval()
    results = []
    t0 = time.time()
    
    with torch.no_grad():
        for i in range(count):
            # Comme dans ton code : on commence avec <START>
            curr_input = torch.tensor([[1]]).to(device) 
            hidden = None
            password = ""
            
            for _ in range(max_len):
                output, hidden = model(curr_input, hidden)
                # Température de 0.8 pour varier les sorties
                probs = torch.softmax(output[0, -1, :] / 0.8, dim=-1).cpu().numpy()
                idx = np.random.choice(len(probs), p=probs)
                
                if idx == 2: # <END>
                    break
                
                char = vocab.i2c.get(idx, '')
                if idx > 3: # On ignore PAD, START, END, UNK dans le string final
                    password += char
                
                curr_input = torch.tensor([[idx]]).to(device)
            
            results.append(password)
            if (i + 1) % (count // 10) == 0:
                print(f"  Progression: {(i+1)/count*100:3.0f}% | Temps écoulé: {time.time()-t0:.1f}s")

    with open(filename, 'w', encoding='utf-8') as f:
        f.write("\n".join(results))

# ==========================================
# MAIN
# ==========================================

if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument("--train_file", default="train.txt", type=str)
    parser.add_argument("--epochs", default=10, type=int)
    parser.add_argument("--hidden_size", default=256, type=int)
    parser.add_argument("--lr", default=0.001, type=float)
    args = parser.parse_known_args()[0]

    # Chargement et Shuffling (Crucial pour éviter le tout numérique)
    with open(args.train_file, 'r', encoding='utf-8', errors='ignore') as f:
        lines = [l.strip() for l in f if l.strip()]
    random.shuffle(lines)

    vocab = Vocab()
    vocab.build(lines)

    dataset = PwdDataset(lines, vocab, seq_len=20)
    loader = DataLoader(dataset, batch_size=512, shuffle=True)

    # Entraînement du GRU (modèle souvent plus efficace pour les séquences courtes)
    model = PasswordRNN(len(vocab.c2i), args.hidden_size, n_layers=2, model_type='GRU')
    train_model(model, loader, args.epochs, args.lr)

    # Génération des fichiers demandés
    generate_list = [(10000, "10k.txt"), (100000, "100k.txt"), (1000000, "1M.txt")]
    for count, fname in generate_list:
        sample_passwords(model, vocab, count, fname)