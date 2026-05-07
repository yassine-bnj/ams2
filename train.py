# #!/usr/bin/env python3
# # -*- coding: utf-8 -*-
# """
# train.py - Entraine LSTM et GRU sur le corpus complet
# Usage :
#     python train.py
#     python train.py --epochs 50 --gen_size 10000
# """

# import argparse
# import os
# import re
# import json
# import random
# import time
# from collections import Counter

# import torch
# import torch.nn as nn
# from torch.utils.data import Dataset, DataLoader
# from tqdm import tqdm

# # ── Arguments ──────────────────────────────────────────────────────────────────
# parser = argparse.ArgumentParser()
# parser.add_argument('--train_file',  default='train.txt')
# parser.add_argument('--output_dir',  default='results_full_version1')
# parser.add_argument('--epochs',      type=int,   default=50)
# parser.add_argument('--patience',    type=int,   default=5)
# parser.add_argument('--hidden_dim',  type=int,   default=256)
# parser.add_argument('--model', default='both', choices=['LSTM','GRU','both'], help='Modele a entrainer : LSTM, GRU, ou both')
# args = parser.parse_args()

# # ── Hyperparamètres ────────────────────────────────────────────────────────────
# TRAIN_FILE      = args.train_file
# OUTPUT_DIR      = args.output_dir
# EPOCHS          = args.epochs
# PATIENCE        = args.patience
# EMBEDDING_DIM   = 128
# HIDDEN_DIM      = args.hidden_dim
# NUM_LAYERS      = 3
# DROPOUT         = 0.2
# BATCH_SIZE      = 256
# LEARNING_RATE   = 0.001
# SEQUENCE_LENGTH = 20
# MIN_DELTA       = 0.001
# VAL_SPLIT       = 0.1    # 10% pour la validation

# os.makedirs(OUTPUT_DIR, exist_ok=True)

# print("=" * 60, flush=True)
# print("  ENTRAINEMENT LSTM & GRU - CORPUS COMPLET", flush=True)
# print("=" * 60, flush=True)
# print(f"  Fichier       : {TRAIN_FILE}", flush=True)
# print(f"  Epochs max    : {EPOCHS}  (early stopping patience={PATIENCE})", flush=True)
# print(f"  Hidden dim    : {HIDDEN_DIM}", flush=True)
# print(f"  Output        : {OUTPUT_DIR}/", flush=True)
# print("=" * 60, flush=True)

# # ── Chargement du corpus complet ───────────────────────────────────────────────
# print("\nChargement du corpus...", flush=True)
# with open(TRAIN_FILE, 'r', encoding='utf-8', errors='ignore') as f:
#     passwords = [line.strip() for line in f if line.strip()]

# print(f"  {len(passwords):,} mots de passe charges", flush=True)
# print(f"  Exemples : {passwords[:3]}  ...  {passwords[-3:]}", flush=True)

# # ── Vocabulaire ────────────────────────────────────────────────────────────────
# class Vocab:
#     def __init__(self):
#         self.c2i = {'<PAD>': 0, '<START>': 1, '<END>': 2}
#         self.i2c = {0: '<PAD>', 1: '<START>', 2: '<END>'}

#     def build(self, pwds):
#         for ch, _ in Counter(''.join(pwds)).most_common():
#             if ch not in self.c2i:
#                 i = len(self.c2i)
#                 self.c2i[ch] = i
#                 self.i2c[i]  = ch
#         print(f"  Vocabulaire : {len(self.c2i)} caracteres", flush=True)

#     def encode(self, pwd):
#         return [self.c2i.get(c, 0) for c in pwd]

#     def decode(self, ids):
#         skip = {0, 1, 2}
#         return ''.join(self.i2c[i] for i in ids if i not in skip and i in self.i2c)

#     def __len__(self):
#         return len(self.c2i)

# # ── Dataset ────────────────────────────────────────────────────────────────────
# class PwdDataset(Dataset):
#     def __init__(self, pwds, vocab, seq_len):
#         self.data  = pwds
#         self.vocab = vocab
#         self.seq   = seq_len

#     def __len__(self):
#         return len(self.data)

#     def __getitem__(self, idx):
#         enc = [1] + self.vocab.encode(self.data[idx]) + [2]
#         if len(enc) > self.seq + 1:
#             enc = enc[:self.seq + 1]
#         else:
#             enc += [0] * (self.seq + 1 - len(enc))
#         return torch.tensor(enc[:-1]), torch.tensor(enc[1:])

# # ── Modèles ────────────────────────────────────────────────────────────────────
# class LSTMModel(nn.Module):
#     def __init__(self, vs):
#         super().__init__()
#         self.emb  = nn.Embedding(vs, EMBEDDING_DIM, padding_idx=0)
#         self.lstm = nn.LSTM(EMBEDDING_DIM, HIDDEN_DIM, NUM_LAYERS,
#                             batch_first=True, dropout=DROPOUT)
#         self.fc   = nn.Linear(HIDDEN_DIM, vs)
#         self.drop = nn.Dropout(DROPOUT)

#     def forward(self, x, h=None):
#         o, h = self.lstm(self.drop(self.emb(x)), h)
#         return self.fc(self.drop(o)), h

# class GRUModel(nn.Module):
#     def __init__(self, vs):
#         super().__init__()
#         self.emb = nn.Embedding(vs, EMBEDDING_DIM, padding_idx=0)
#         self.gru = nn.GRU(EMBEDDING_DIM, HIDDEN_DIM, NUM_LAYERS,
#                           batch_first=True, dropout=DROPOUT)
#         self.fc  = nn.Linear(HIDDEN_DIM, vs)
#         self.drop= nn.Dropout(DROPOUT)

#     def forward(self, x, h=None):
#         o, h = self.gru(self.drop(self.emb(x)), h)
#         return self.fc(self.drop(o)), h

# # ── Entraînement avec Early Stopping ──────────────────────────────────────────
# def train_model(model, train_dl, val_dl, device, model_name):
#     criterion = nn.CrossEntropyLoss(ignore_index=0)
#     optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

#     # Scheduler : reduit le LR par 2 quand la val loss ne s'ameliore
#     # plus pendant 3 epochs consecutives
#     scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
#         optimizer,
#         mode='min',
#         factor=0.5,
#         patience=3,
#         verbose=True
#     )

#     train_losses      = []
#     val_losses        = []
#     best_val_loss     = float('inf')
#     epochs_no_improve = 0
#     best_epoch        = 0
#     best_path         = os.path.join(OUTPUT_DIR, f'best_{model_name.lower()}.pth')
#     t0                = time.time()
#     n_batches         = len(train_dl)

#     for ep in range(EPOCHS):

#         # -- Entrainement --
#         model.train()
#         total = 0
#         t_ep  = time.time()

#         for batch_idx, (inp, tgt) in enumerate(train_dl):
#             inp, tgt = inp.to(device), tgt.to(device)
#             optimizer.zero_grad()
#             out, _ = model(inp)
#             loss = criterion(out.view(-1, out.size(-1)), tgt.view(-1))
#             loss.backward()
#             nn.utils.clip_grad_norm_(model.parameters(), 1.0)
#             optimizer.step()
#             total += loss.item()

#             if (batch_idx + 1) % 200 == 0:
#                 print(f"  Epoch {ep+1:3d}/{EPOCHS}  "
#                       f"Batch {batch_idx+1:4d}/{n_batches}  "
#                       f"Train Loss: {total/(batch_idx+1):.4f}", flush=True)

#         avg_train = total / n_batches
#         train_losses.append(avg_train)

#         # -- Validation --
#         model.eval()
#         val_total    = 0
#         correct      = 0
#         total_tokens = 0
#         with torch.no_grad():
#             for inp, tgt in val_dl:
#                 inp, tgt = inp.to(device), tgt.to(device)
#                 out, _   = model(inp)
#                 val_total += criterion(out.view(-1, out.size(-1)), tgt.view(-1)).item()
#                 preds        = out.argmax(dim=-1)
#                 mask         = tgt != 0
#                 correct      += (preds[mask] == tgt[mask]).sum().item()
#                 total_tokens += mask.sum().item()

#         avg_val  = val_total / len(val_dl)
#         accuracy = correct / total_tokens * 100 if total_tokens > 0 else 0
#         val_losses.append(avg_val)

#         # Appel du scheduler : reduit le LR si val loss stagne
#         scheduler.step(avg_val)
#         current_lr = optimizer.param_groups[0]['lr']

#         ep_time   = time.time() - t_ep
#         elapsed   = time.time() - t0
#         remaining = (elapsed / (ep + 1)) * (EPOCHS - ep - 1)
#         gap       = avg_val - avg_train

#         if gap > 0.3:
#             warn = "  [!] SURAPPRENTISSAGE DETECTE"
#         elif gap > 0.15:
#             warn = "  [~] Ecart val/train croissant, surveiller"
#         else:
#             warn = ""

#         print(f"  Epoch {ep+1:3d}/{EPOCHS}  "
#               f"Train: {avg_train:.4f}  Val: {avg_val:.4f}  "
#               f"Acc: {accuracy:.1f}%  "
#               f"LR: {current_lr:.6f}  "
#               f"Gap: {gap:+.4f}  "
#               f"Duree: {ep_time:.0f}s  Reste: {remaining/60:.1f}min"
#               f"{warn}", flush=True)

#         # -- Early stopping --
#         if avg_val < best_val_loss - MIN_DELTA:
#             best_val_loss     = avg_val
#             best_epoch        = ep + 1
#             epochs_no_improve = 0
#             torch.save(model.state_dict(), best_path)
#             print(f"     --> Meilleur modele sauvegarde (val={avg_val:.4f}  acc={accuracy:.1f}%)", flush=True)
#         else:
#             epochs_no_improve += 1
#             print(f"     --> Pas d'amelioration ({epochs_no_improve}/{PATIENCE})", flush=True)
#             if epochs_no_improve >= PATIENCE:
#                 print(f"\n  [STOP] Early stopping a l'epoch {ep+1}", flush=True)
#                 print(f"         Meilleur epoch : {best_epoch}  val={best_val_loss:.4f}", flush=True)
#                 model.load_state_dict(torch.load(best_path))
#                 break

#     total_time = time.time() - t0
#     print(f"\n  Termine : {ep+1} epochs  |  Meilleur epoch : {best_epoch}  |  "
#           f"Meilleure val loss : {best_val_loss:.4f}", flush=True)

#     return train_losses, val_losses, total_time, best_epoch

# # ── Analyse rapide ─────────────────────────────────────────────────────────────
# def analyze(pwds, label):
#     n = len(pwds)
#     if n == 0:
#         return {}
#     only_digits  = sum(1 for p in pwds if p.isdigit())
#     only_letters = sum(1 for p in pwds if p.isalpha())
#     mixed        = sum(1 for p in pwds if re.search(r'[a-zA-Z]', p) and re.search(r'[0-9]', p))
#     unique       = len(set(pwds))
#     avg_len      = sum(len(p) for p in pwds) / n

#     print(f"\n  Analyse [{label}]", flush=True)
#     print(f"    100% Chiffres  : {only_digits:>6} ({only_digits/n*100:>5.1f}%)", flush=True)
#     print(f"    100% Lettres   : {only_letters:>6} ({only_letters/n*100:>5.1f}%)", flush=True)
#     print(f"    Lettres+Chiff. : {mixed:>6} ({mixed/n*100:>5.1f}%)", flush=True)
#     print(f"    Unicite        : {unique:>6} ({unique/n*100:>5.1f}%)", flush=True)
#     print(f"    Longueur moy.  : {avg_len:.2f}", flush=True)
#     print(f"    Exemples       : {pwds[:5]}", flush=True)

#     return {
#         'total': n, 'unique': unique,
#         'pct_unique':  round(unique/n*100, 2),
#         'pct_digits':  round(only_digits/n*100, 2),
#         'pct_letters': round(only_letters/n*100, 2),
#         'pct_mixed':   round(mixed/n*100, 2),
#         'avg_length':  round(avg_len, 2),
#     }

# # ══════════════════════════════════════════════════════════════
# # MAIN
# # ══════════════════════════════════════════════════════════════
# device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
# print(f"\nDevice : {device}", flush=True)

# # Vocabulaire
# vocab = Vocab()
# vocab.build(passwords)

# # Split 90% train / 10% validation
# random.seed(42)
# random.shuffle(passwords)
# split     = int(len(passwords) * (1 - VAL_SPLIT))
# train_pwd = passwords[:split]
# val_pwd   = passwords[split:]
# print(f"\nSplit : {len(train_pwd):,} train  |  {len(val_pwd):,} validation", flush=True)

# train_ds = PwdDataset(train_pwd, vocab, SEQUENCE_LENGTH)
# val_ds   = PwdDataset(val_pwd,   vocab, SEQUENCE_LENGTH)
# train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
# val_dl   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False)

# all_results = {}

# # Selection du modele a entrainer
# all_models = [('LSTM', LSTMModel), ('GRU', GRUModel)]
# if args.model != 'both':
#     all_models = [(mn, mc) for mn, mc in all_models if mn == args.model]

# for model_name, ModelClass in all_models:
#     print(f"\n{'=' * 60}", flush=True)
#     print(f"  ENTRAINEMENT {model_name}", flush=True)
#     print(f"{'=' * 60}", flush=True)

#     model     = ModelClass(len(vocab)).to(device)
#     nb_params = sum(p.numel() for p in model.parameters())
#     print(f"  Parametres : {nb_params:,}", flush=True)

#     train_losses, val_losses, train_time, best_epoch = train_model(
#         model, train_dl, val_dl, device, model_name
#     )

#     # Sauvegarde modèle final
#     model_path = os.path.join(OUTPUT_DIR, f'{model_name.lower()}.pth')
#     torch.save({
#         'state':         model.state_dict(),
#         'vocab':         vocab,
#         'model':         model_name,
#         'best_epoch':    best_epoch,
#         'best_val_loss': min(val_losses),
#     }, model_path)
#     print(f"\n  Modele sauvegarde : {model_path}", flush=True)
#     print(f"  Temps total       : {train_time/60:.1f} min", flush=True)



#     all_results[model_name] = {
#         'train_losses':     train_losses,
#         'val_losses':       val_losses,
#         'train_time_min':   round(train_time / 60, 1),
#         'best_epoch':       best_epoch,
#         'best_val_loss':    round(min(val_losses), 4),
#         'final_train_loss': round(train_losses[-1], 4),
#         # 'stats':            stats,
#     }

# #!/usr/bin/env python3
# # -*- coding: utf-8 -*-
# """
# Phase 2 : Modèles LSTM et GRU - VERSION OPTIMISÉE
# Accuracy cible : 45-50%
# """

# import torch
# import torch.nn as nn
# import torch.optim as optim
# from torch.utils.data import Dataset, DataLoader
# import numpy as np
# from collections import Counter
# from tqdm import tqdm
# import os
# import re
# import json

# # ============== CONFIGURATION OPTIMISÉE ==============
# class Config:
#     TRAIN_FILE = "train.txt"
#     OUTPUT_DIR = "generated_passwords"
    
#     # Modèle (AUGMENTÉ)
#     VOCAB_SIZE = 100
#     MAX_LENGTH = 30          # Réduit de 50
#     EMBEDDING_DIM = 256      # Augmenté de 128
#     HIDDEN_DIM = 1024        # Augmenté de 512
#     NUM_LAYERS = 2
#     DROPOUT = 0.3            # Augmenté de 0.2
    
#     # Entraînement (OPTIMISÉ)
#     BATCH_SIZE = 128         # Augmenté de 64
#     EPOCHS = 50
#     LEARNING_RATE = 0.005    # Augmenté de 0.001
#     SEQUENCE_LENGTH = 15     # Réduit de 20
    
#     # Génération
#     TEMPERATURE = 1.5

# config = Config()

# # ============== VOCABULAIRE ==============
# class CharVocabulary:
#     def __init__(self):
#         self.char2idx = {}
#         self.idx2char = {}
#         self.special_tokens = {'<PAD>': 0, '<START>': 1, '<END>': 2}
        
#     def build(self, passwords):
#         self.char2idx = self.special_tokens.copy()
#         all_chars = ''.join(passwords)
#         char_counts = Counter(all_chars)
        
#         print(f"🔍 Caractères uniques: {len(char_counts)}")
#         print(f"📝 Top 10: {char_counts.most_common(10)}")
        
#         for char, _ in char_counts.most_common():
#             if char not in self.char2idx:
#                 self.char2idx[char] = len(self.char2idx)
        
#         self.idx2char = {v: k for k, v in self.char2idx.items()}
        
#         print(f"✓ Vocabulaire: {len(self.char2idx)} caractères")
#         letters = sum(1 for c in self.char2idx if c.isalpha())
#         digits = sum(1 for c in self.char2idx if c.isdigit())
#         specials = sum(1 for c in self.char2idx if not c.isalnum() and c not in self.special_tokens)
#         print(f"  - Lettres: {letters}, Chiffres: {digits}, Spéciaux: {specials}")
        
#     def encode(self, password):
#         return [self.char2idx.get(c, 0) for c in password]
    
#     def decode(self, indices):
#         return ''.join([self.idx2char.get(i, '') for i in indices])
    
#     def __len__(self):
#         return len(self.char2idx)

# # ============== DATASET ==============
# class PasswordDataset(Dataset):
#     def __init__(self, passwords, vocab, seq_length):
#         self.passwords = passwords
#         self.vocab = vocab
#         self.seq_length = seq_length
        
#     def __len__(self):
#         return len(self.passwords)
    
#     def __getitem__(self, idx):
#         password = self.passwords[idx]
#         encoded = [self.vocab.char2idx['<START>']]
#         encoded.extend(self.vocab.encode(password))
#         encoded.append(self.vocab.char2idx['<END>'])
        
#         if len(encoded) > self.seq_length + 1:
#             encoded = encoded[:self.seq_length + 1]
#         else:
#             encoded.extend([0] * (self.seq_length + 1 - len(encoded)))
        
#         input_seq = encoded[:-1]
#         target_seq = encoded[1:]
        
#         return torch.tensor(input_seq, dtype=torch.long), \
#                torch.tensor(target_seq, dtype=torch.long)

# # ============== MODÈLES ==============
# class LSTMModel(nn.Module):
#     def __init__(self, vocab_size, embedding_dim, hidden_dim, num_layers, dropout):
#         super(LSTMModel, self).__init__()
#         self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
#         self.lstm = nn.LSTM(embedding_dim, hidden_dim, num_layers, 
#                            batch_first=True, dropout=dropout if num_layers > 1 else 0)
#         self.fc = nn.Linear(hidden_dim, vocab_size)
#         self.dropout = nn.Dropout(dropout)
        
#     def forward(self, x, hidden=None):
#         embedded = self.dropout(self.embedding(x))
#         output, hidden = self.lstm(embedded, hidden)
#         output = self.dropout(output)
#         return self.fc(output), hidden

# class GRUModel(nn.Module):
#     def __init__(self, vocab_size, embedding_dim, hidden_dim, num_layers, dropout):
#         super(GRUModel, self).__init__()
#         self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
#         self.gru = nn.GRU(embedding_dim, hidden_dim, num_layers, 
#                          batch_first=True, dropout=dropout if num_layers > 1 else 0)
#         self.fc = nn.Linear(hidden_dim, vocab_size)
#         self.dropout = nn.Dropout(dropout)
        
#     def forward(self, x, hidden=None):
#         embedded = self.dropout(self.embedding(x))
#         output, hidden = self.gru(embedded, hidden)
#         output = self.dropout(output)
#         return self.fc(output), hidden

# # ============== GÉNÉRATEUR ==============
# class PasswordGenerator:
#     def __init__(self, model_type='lstm'):
#         self.model_type = model_type
#         self.vocab = CharVocabulary()
#         self.model = None
#         self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
#         self.train_accuracy = []
        
#         print(f"🚀 Device: {self.device}")
#         if torch.cuda.is_available():
#             print(f"📊 GPU: {torch.cuda.get_device_name(0)}")
        
#     def prepare_data(self, passwords, seq_length=config.SEQUENCE_LENGTH):
#         # Filtrer les mots de passe trop courts/longs
#         passwords = [p for p in passwords if 4 <= len(p) <= 20]
#         print(f"✓ {len(passwords)} mots de passe après filtrage")
        
#         self.vocab.build(passwords)
#         dataset = PasswordDataset(passwords, self.vocab, seq_length)
#         return DataLoader(dataset, batch_size=config.BATCH_SIZE, shuffle=True)
    
#     def create_model(self, vocab_size):
#         if self.model_type == 'lstm':
#             model = LSTMModel(vocab_size, config.EMBEDDING_DIM, config.HIDDEN_DIM, 
#                             config.NUM_LAYERS, config.DROPOUT)
#         else:
#             model = GRUModel(vocab_size, config.EMBEDDING_DIM, config.HIDDEN_DIM, 
#                            config.NUM_LAYERS, config.DROPOUT)
#         self.model = model.to(self.device)
#         return self.model
    
#     def train(self, dataloader, epochs=config.EPOCHS):
#         criterion = nn.CrossEntropyLoss(ignore_index=0)
#         optimizer = optim.Adam(self.model.parameters(), lr=config.LEARNING_RATE)
#         scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=15, gamma=0.5)
        
#         self.model.train()
#         self.train_accuracy = []
        
#         for epoch in range(epochs):
#             total_loss = 0
#             total_correct = 0
#             total_chars = 0
            
#             progress_bar = tqdm(dataloader, desc=f'Epoch {epoch+1}/{epochs}')
            
#             for input_seq, target_seq in progress_bar:
#                 input_seq = input_seq.to(self.device)
#                 target_seq = target_seq.to(self.device)
                
#                 optimizer.zero_grad()
#                 output, _ = self.model(input_seq)
#                 output = output.view(-1, output.size(-1))
#                 target_seq = target_seq.view(-1)
                
#                 loss = criterion(output, target_seq)
#                 loss.backward()
#                 torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
#                 optimizer.step()
                
#                 total_loss += loss.item()
                
#                 # ✅ CALCUL D'ACCURACY CORRIGÉ (exclut le padding)
#                 mask = target_seq != 0
#                 _, predicted = torch.max(output.data, 1)
#                 total_correct += (predicted[mask] == target_seq[mask]).sum().item()
#                 total_chars += mask.sum().item()
                
#                 epoch_accuracy = 100 * total_correct / total_chars if total_chars > 0 else 0
#                 progress_bar.set_postfix({'loss': f'{loss.item():.4f}', 'acc': f'{epoch_accuracy:.2f}%'})
            
#             scheduler.step()
#             avg_loss = total_loss / len(dataloader)
#             epoch_accuracy = 100 * total_correct / total_chars if total_chars > 0 else 0
#             self.train_accuracy.append(epoch_accuracy)
            
#             print(f'Epoch {epoch+1}/{epochs} - Loss: {avg_loss:.4f} - Accuracy: {epoch_accuracy:.2f}%')
        
#         return avg_loss, epoch_accuracy
    
#     def generate(self, num_passwords, max_length=config.MAX_LENGTH, temperature=config.TEMPERATURE):
#         self.model.eval()
#         passwords = []
#         start_idx = self.vocab.char2idx['<START>']
#         end_idx = self.vocab.char2idx['<END>']
        
#         with torch.no_grad():
#             for _ in tqdm(range(num_passwords), desc='Génération'):
#                 input_seq = torch.tensor([[start_idx]], dtype=torch.long).to(self.device)
#                 hidden = None
#                 chars = []
                
#                 for _ in range(max_length):
#                     output, hidden = self.model(input_seq, hidden)
#                     logits = output[0, -1, :] / temperature
#                     probs = torch.softmax(logits, dim=0)
#                     next_idx = torch.multinomial(probs, 1).item()
                    
#                     if next_idx == end_idx or next_idx == 0:
#                         break
#                     if next_idx == start_idx:
#                         continue
                    
#                     chars.append(next_idx)
#                     input_seq = torch.tensor([[next_idx]], dtype=torch.long).to(self.device)
                
#                 pwd = self.vocab.decode(chars)
#                 if pwd:
#                     passwords.append(pwd)
        
#         return passwords
    
#     def evaluate_quality(self, passwords):
#         if not passwords:
#             return {}
        
#         metrics = {
#             'total': len(passwords),
#             'unique': len(set(passwords)),
#             'uniqueness_ratio': len(set(passwords)) / len(passwords),
#             'avg_length': np.mean([len(p) for p in passwords]),
#             'only_digits': sum(1 for p in passwords if p.isdigit()),
#             'only_letters': sum(1 for p in passwords if p.isalpha()),
#             'mixed': sum(1 for p in passwords if not p.isdigit() and not p.isalpha()),
#             'with_special': sum(1 for p in passwords if re.search(r'[^a-zA-Z0-9]', p)),
#         }
        
#         metrics['pct_digits'] = metrics['only_digits'] / metrics['total'] * 100
#         metrics['pct_letters'] = metrics['only_letters'] / metrics['total'] * 100
#         metrics['pct_mixed'] = metrics['mixed'] / metrics['total'] * 100
#         metrics['quality_score'] = metrics['pct_mixed'] * 0.5 + metrics['uniqueness_ratio'] * 20
        
#         return metrics

# # ============== COMPARAISON ==============
# def compare_models(passwords, epochs=50):
#     print("\n" + "="*70)
#     print("🔬 COMPARAISON LSTM vs GRU - VERSION OPTIMISÉE")
#     print("="*70)
    
#     results = []
    
#     for model_type in ['lstm', 'gru']:
#         print(f"\n🚀 Modèle {model_type.upper()}...")
        
#         generator = PasswordGenerator(model_type)
#         dataloader = generator.prepare_data(passwords)
#         generator.create_model(len(generator.vocab))
        
#         import time
#         start_time = time.time()
#         final_loss, final_accuracy = generator.train(dataloader, epochs=epochs)
#         training_time = time.time() - start_time
        
#         test_passwords = generator.generate(100, temperature=1.5)
#         quality = generator.evaluate_quality(test_passwords)
        
#         results.append({
#             'model': model_type.upper(),
#             'final_loss': final_loss,
#             'final_accuracy': final_accuracy,
#             'training_time': training_time,
#             'pct_digits': quality['pct_digits'],
#             'pct_letters': quality['pct_letters'],
#             'pct_mixed': quality['pct_mixed'],
#             'quality_score': quality['quality_score'],
#             'samples': test_passwords[:5]
#         })
        
#         print(f"\n  ✓ Loss: {final_loss:.4f}")
#         print(f"  ✓ Accuracy: {final_accuracy:.2f}%")
#         print(f"  ✓ Temps: {training_time:.2f}s")
#         print(f"  ✓ % Mixte: {quality['pct_mixed']:.2f}%")
#         print(f"  ✓ Exemples: {test_passwords[:3]}")
    
#     print("\n" + "="*70)
#     print("📊 TABLEAU FINAL")
#     print("="*70)
#     print(f"{'Modèle':<10} {'Loss':<12} {'Accuracy':<12} {'Temps':<10} {'Mixte':<10}")
#     print("-"*70)
    
#     for r in results:
#         print(f"{r['model']:<10} {r['final_loss']:<12.4f} {r['final_accuracy']:<11.2f}% "
#               f"{r['training_time']:<10.2f}s {r['pct_mixed']:<10.2f}%")
    
#     best = max(results, key=lambda x: x['final_accuracy'])
#     print(f"\n🏆 MEILLEUR: {best['model']} - Accuracy: {best['final_accuracy']:.2f}%")
    
#     return results

# if __name__ == "__main__":
#     print("📂 Chargement des données...")
#     with open(config.TRAIN_FILE, 'r', encoding='utf-8', errors='ignore') as f:
#         passwords = [line.strip() for line in f if line.strip()]
    
#     print(f"📊 {len(passwords)} mots de passe chargés")
    
#     results = compare_models(passwords, epochs=config.EPOCHS)
    
#     os.makedirs(config.OUTPUT_DIR, exist_ok=True)
#     with open(f'{config.OUTPUT_DIR}/model_comparison.json', 'w', encoding='utf-8') as f:
#         json.dump(results, f, indent=2, ensure_ascii=False)
    
#     print(f"\n✓ Résultats sauvegardés: {config.OUTPUT_DIR}/model_comparison.json")

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Phase 2 : LSTM/GRU + Dense Layers (Architecture Hybride)
Accuracy cible : 45-50%
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
from collections import Counter
from tqdm import tqdm
import os
import json

# ============== CONFIGURATION ==============
class Config:
    TRAIN_FILE = "train.txt"
    OUTPUT_DIR = "generated_passwords"
    
    # Modèle
    VOCAB_SIZE = 100
    MAX_LENGTH = 30
    EMBEDDING_DIM = 256
    HIDDEN_DIM = 512
    NUM_LAYERS = 2
    DROPOUT = 0.3
    
    # Dense Layers (CE QUE TON AMI UTILISE)
    DENSE_DIM_1 = 512      # ← Première couche Dense
    DENSE_DIM_2 = 256      # ← Deuxième couche Dense
    
    # Entraînement
    BATCH_SIZE = 128
    EPOCHS = 50
    LEARNING_RATE = 0.005
    SEQUENCE_LENGTH = 12   # Réduit pour meilleure accuracy
    
    # Génération
    TEMPERATURE = 1.5

config = Config()

# ============== VOCABULAIRE ==============
class CharVocabulary:
    def __init__(self):
        self.char2idx = {'<PAD>': 0, '<START>': 1, '<END>': 2}
        self.idx2char = {0: '<PAD>', 1: '<START>', 2: '<END>'}
        
    def build(self, passwords):
        all_chars = ''.join(passwords)
        char_counts = Counter(all_chars)
        for char, _ in char_counts.most_common():
            if char not in self.char2idx:
                idx = len(self.char2idx)
                self.char2idx[char] = idx
                self.idx2char[idx] = char
        print(f"✓ Vocabulaire: {len(self.char2idx)} caractères")
        
    def encode(self, pwd):
        return [self.char2idx.get(c, 0) for c in pwd]
    
    def decode(self, indices):
        return ''.join([self.idx2char.get(i, '') for i in indices])
    
    def __len__(self):
        return len(self.char2idx)

# ============== DATASET ==============
class PasswordDataset(Dataset):
    def __init__(self, passwords, vocab, seq_length):
        self.passwords = passwords
        self.vocab = vocab
        self.seq_length = seq_length
        
    def __len__(self):
        return len(self.passwords)
    
    def __getitem__(self, idx):
        password = self.passwords[idx][:self.seq_length]
        encoded = [self.vocab.char2idx['<START>']]
        encoded.extend(self.vocab.encode(password))
        encoded.append(self.vocab.char2idx['<END>'])
        
        if len(encoded) > self.seq_length + 1:
            encoded = encoded[:self.seq_length + 1]
        else:
            encoded.extend([0] * (self.seq_length + 1 - len(encoded)))
        
        input_seq = encoded[:-1]
        target_seq = encoded[1:]
        
        return torch.tensor(input_seq, dtype=torch.long), \
               torch.tensor(target_seq, dtype=torch.long)

# ============== MODÈLES AVEC DENSE ==============
class LSTMWithDense(nn.Module):
    """LSTM + Dense Layers (comme ton ami)"""
    
    def __init__(self, vocab_size, embedding_dim, hidden_dim, num_layers, 
                 dense_dim_1, dense_dim_2, dropout=0.3):
        super(LSTMWithDense, self).__init__()
        
        # Embedding
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        
        # LSTM
        self.lstm = nn.LSTM(
            embedding_dim, hidden_dim, num_layers,
            batch_first=True, dropout=dropout if num_layers > 1 else 0
        )
        
        # ← COUCHES DENSE (CE QUE TON AMI UTILISE)
        self.dense1 = nn.Linear(hidden_dim, dense_dim_1)
        self.dense2 = nn.Linear(dense_dim_1, dense_dim_2)
        self.output = nn.Linear(dense_dim_2, vocab_size)
        
        # Activation et Dropout
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x, hidden=None):
        # Embedding
        embedded = self.dropout(self.embedding(x))
        
        # LSTM
        lstm_out, hidden = self.lstm(embedded, hidden)
        
        # ← Dense Layers
        out = self.dropout(self.relu(self.dense1(lstm_out)))
        out = self.dropout(self.relu(self.dense2(out)))
        out = self.output(out)
        
        return out, hidden

class GRUWithDense(nn.Module):
    """GRU + Dense Layers"""
    
    def __init__(self, vocab_size, embedding_dim, hidden_dim, num_layers,
                 dense_dim_1, dense_dim_2, dropout=0.3):
        super(GRUWithDense, self).__init__()
        
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        
        self.gru = nn.GRU(
            embedding_dim, hidden_dim, num_layers,
            batch_first=True, dropout=dropout if num_layers > 1 else 0
        )
        
        # ← Dense Layers
        self.dense1 = nn.Linear(hidden_dim, dense_dim_1)
        self.dense2 = nn.Linear(dense_dim_1, dense_dim_2)
        self.output = nn.Linear(dense_dim_2, vocab_size)
        
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x, hidden=None):
        embedded = self.dropout(self.embedding(x))
        gru_out, hidden = self.gru(embedded, hidden)
        
        # ← Dense Layers
        out = self.dropout(self.relu(self.dense1(gru_out)))
        out = self.dropout(self.relu(self.dense2(out)))
        out = self.output(out)
        
        return out, hidden

# ============== ENTRAÎNEMENT ==============
class PasswordGenerator:
    def __init__(self, model_type='lstm'):
        self.model_type = model_type
        self.vocab = CharVocabulary()
        self.model = None
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.train_accuracy = []
        print(f"🚀 Device: {self.device}")
        
    def prepare_data(self, passwords, seq_length=config.SEQUENCE_LENGTH):
        # Filtrer les mots de passe
        passwords = [p for p in passwords if 4 <= len(p) <= 20]
        print(f"✓ {len(passwords)} mots de passe après filtrage")
        
        self.vocab.build(passwords)
        dataset = PasswordDataset(passwords, self.vocab, seq_length)
        return DataLoader(dataset, batch_size=config.BATCH_SIZE, shuffle=True)
    
    def create_model(self, vocab_size):
        if self.model_type == 'lstm':
            model = LSTMWithDense(
                vocab_size, config.EMBEDDING_DIM, config.HIDDEN_DIM,
                config.NUM_LAYERS, config.DENSE_DIM_1, config.DENSE_DIM_2,
                config.DROPOUT
            )
        else:
            model = GRUWithDense(
                vocab_size, config.EMBEDDING_DIM, config.HIDDEN_DIM,
                config.NUM_LAYERS, config.DENSE_DIM_1, config.DENSE_DIM_2,
                config.DROPOUT
            )
        
        self.model = model.to(self.device)
        
        # Afficher l'architecture
        print(f"\n📐 Architecture du modèle:")
        print(f"   Embedding: {config.EMBEDDING_DIM}")
        print(f"   {self.model_type.upper()}: {config.HIDDEN_DIM} (×{config.NUM_LAYERS})")
        print(f"   Dense 1: {config.DENSE_DIM_1} ← C'est ça que ton ami utilise!")
        print(f"   Dense 2: {config.DENSE_DIM_2}")
        print(f"   Output: {vocab_size}")
        
        return self.model
    
    def train(self, dataloader, epochs=config.EPOCHS):
        criterion = nn.CrossEntropyLoss(ignore_index=0)
        optimizer = optim.Adam(self.model.parameters(), lr=config.LEARNING_RATE)
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=15, gamma=0.5)
        
        self.model.train()
        self.train_accuracy = []
        
        for epoch in range(epochs):
            total_loss = 0
            total_correct = 0
            total_chars = 0
            
            progress_bar = tqdm(dataloader, desc=f'Epoch {epoch+1}/{epochs}')
            
            for input_seq, target_seq in progress_bar:
                input_seq = input_seq.to(self.device)
                target_seq = target_seq.to(self.device)
                
                optimizer.zero_grad()
                output, _ = self.model(input_seq)
                output = output.view(-1, output.size(-1))
                target_seq = target_seq.view(-1)
                
                loss = criterion(output, target_seq)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()
                
                total_loss += loss.item()
                
                # Accuracy (exclut padding)
                mask = target_seq != 0
                _, predicted = torch.max(output.data, 1)
                total_correct += (predicted[mask] == target_seq[mask]).sum().item()
                total_chars += mask.sum().item()
                
                epoch_accuracy = 100 * total_correct / total_chars if total_chars > 0 else 0
                progress_bar.set_postfix({'loss': f'{loss.item():.4f}', 'acc': f'{epoch_accuracy:.2f}%'})
            
            scheduler.step()
            avg_loss = total_loss / len(dataloader)
            epoch_accuracy = 100 * total_correct / total_chars if total_chars > 0 else 0
            self.train_accuracy.append(epoch_accuracy)
            
            print(f'Epoch {epoch+1}/{epochs} - Loss: {avg_loss:.4f} - Accuracy: {epoch_accuracy:.2f}%')
        
        return avg_loss, epoch_accuracy
    
    def generate(self, num_passwords, max_length=30, temperature=1.5):
        self.model.eval()
        passwords = []
        start_idx = self.vocab.char2idx['<START>']
        end_idx = self.vocab.char2idx['<END>']
        
        with torch.no_grad():
            for _ in tqdm(range(num_passwords), desc='Génération'):
                input_seq = torch.tensor([[start_idx]], dtype=torch.long).to(self.device)
                chars = []
                
                for _ in range(max_length):
                    output, _ = self.model(input_seq)
                    logits = output[0, -1, :] / temperature
                    probs = torch.softmax(logits, dim=0)
                    next_idx = torch.multinomial(probs, 1).item()
                    
                    if next_idx == end_idx or next_idx == 0:
                        break
                    if next_idx == start_idx:
                        continue
                    
                    chars.append(next_idx)
                    input_seq = torch.cat([input_seq, torch.tensor([[next_idx]], dtype=torch.long).to(self.device)], dim=1)
                
                pwd = self.vocab.decode(chars)
                if pwd:
                    passwords.append(pwd)
        
        return passwords
    
    def evaluate_quality(self, passwords):
        if not passwords:
            return {}
        
        import re
        metrics = {
            'total': len(passwords),
            'unique': len(set(passwords)),
            'uniqueness_ratio': len(set(passwords)) / len(passwords),
            'avg_length': np.mean([len(p) for p in passwords]),
            'only_digits': sum(1 for p in passwords if p.isdigit()),
            'only_letters': sum(1 for p in passwords if p.isalpha()),
            'mixed': sum(1 for p in passwords if not p.isdigit() and not p.isalpha()),
            'with_special': sum(1 for p in passwords if re.search(r'[^a-zA-Z0-9]', p)),
        }
        
        metrics['pct_digits'] = metrics['only_digits'] / metrics['total'] * 100
        metrics['pct_letters'] = metrics['only_letters'] / metrics['total'] * 100
        metrics['pct_mixed'] = metrics['mixed'] / metrics['total'] * 100
        metrics['quality_score'] = metrics['pct_mixed'] * 0.5 + metrics['uniqueness_ratio'] * 20
        
        return metrics

# ============== MAIN ==============
if __name__ == "__main__":
    print("🔬 LSTM/GRU + Dense Layers - Architecture Hybride")
    print("="*70)
    
    with open(config.TRAIN_FILE, 'r', encoding='utf-8', errors='ignore') as f:
        passwords = [line.strip() for line in f if line.strip()]
    
    print(f"📊 {len(passwords)} mots de passe chargés")
    
    results = []
    
    for model_type in ['lstm', 'gru']:
        print(f"\n{'='*70}")
        print(f"🚀 Modèle {model_type.upper()} + Dense Layers")
        print(f"{'='*70}")
        
        generator = PasswordGenerator(model_type)
        dataloader = generator.prepare_data(passwords[:50000])  # Test sur 50k d'abord
        generator.create_model(len(generator.vocab))
        
        import time
        start_time = time.time()
        final_loss, final_accuracy = generator.train(dataloader, epochs=30)
        training_time = time.time() - start_time
        
        test_passwords = generator.generate(100, temperature=1.5)
        quality = generator.evaluate_quality(test_passwords)
        
        results.append({
            'model': model_type.upper(),
            'final_loss': final_loss,
            'final_accuracy': final_accuracy,
            'training_time': training_time,
            'pct_mixed': quality['pct_mixed'],
            'samples': test_passwords[:5]
        })
        
        print(f"\n  ✓ Loss: {final_loss:.4f}")
        print(f"  ✓ Accuracy: {final_accuracy:.2f}%")
        print(f"  ✓ Temps: {training_time:.2f}s")
        print(f"  ✓ % Mixte: {quality['pct_mixed']:.2f}%")
        print(f"  ✓ Exemples: {test_passwords[:3]}")
    
    print(f"\n{'='*70}")
    print("📊 TABLEAU FINAL")
    print(f"{'='*70}")
    print(f"{'Modèle':<10} {'Loss':<12} {'Accuracy':<12} {'Temps':<10} {'Mixte':<10}")
    print(f"{'-'*70}")
    
    for r in results:
        print(f"{r['model']:<10} {r['final_loss']:<12.4f} {r['final_accuracy']:<11.2f}% "
              f"{r['training_time']:<10.2f}s {r['pct_mixed']:<10.2f}%")
    
    best = max(results, key=lambda x: x['final_accuracy'])
    print(f"\n🏆 MEILLEUR: {best['model']} - Accuracy: {best['final_accuracy']:.2f}%")
    
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    with open(f'{config.OUTPUT_DIR}/model_comparison_dense.json', 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    print(f"\n✓ Résultats sauvegardés: {config.OUTPUT_DIR}/model_comparison_dense.json")