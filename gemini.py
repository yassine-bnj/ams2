import os
import time
import random
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import numpy as np

# Forcer l'affichage immédiat dans les logs SLURM
def print_flush(*args, **kwargs):
    print(*args, **kwargs, flush=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print_flush(f'--- DEVICE: {device} ---')

# --- NOUVEAUX PARAMÈTRES OPTIMISÉS ---
TRAIN_FILE = 'train.txt'
EVAL_FILE = 'eval.txt'
EPOCHS = 50        # Augmenté à 50
BATCH_SIZE = 256  
SEQ_LEN = 20       # Contexte augmenté à 20
HIDDEN_DIM = 256   # Taille mémoire doublée
NUM_LAYERS = 3     # Profondeur augmentée à 3

# ==========================================
# PHASE 1 : LECTURE & VOCABULAIRE
# ==========================================

def read_fast(filename):
    if not os.path.exists(filename):
        print_flush(f"Erreur : {filename} non trouvé.")
        return []
    with open(filename, 'r', encoding='utf-8', errors='ignore') as f:
        return [line.strip() for line in f if len(line.strip()) > 0]

class Vocab:
    def __init__(self, pwds):
        self.c2i = {'<PAD>': 0, '<START>': 1, '<END>': 2}
        chars = sorted(list(set("".join(pwds))))
        for c in chars:
            if c not in self.c2i:
                self.c2i[c] = len(self.c2i)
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
        else:
            encoded = encoded[:self.seq_len + 1]
        return torch.tensor(encoded[:-1]), torch.tensor(encoded[1:])

# ==========================================
# PHASE 2 : ARCHITECTURE PROFONDE
# ==========================================

class PwdRNN(nn.Module):
    def __init__(self, vs, model_type='GRU'):
        super().__init__()
        self.model_type = model_type
        self.emb = nn.Embedding(vs, 128, padding_idx=0)
        
        if model_type == 'LSTM':
            self.rnn = nn.LSTM(128, HIDDEN_DIM, num_layers=NUM_LAYERS, batch_first=True, dropout=0.3)
        else:
            self.rnn = nn.GRU(128, HIDDEN_DIM, num_layers=NUM_LAYERS, batch_first=True, dropout=0.3)
            
        self.fc = nn.Linear(HIDDEN_DIM, vs)

    def forward(self, x, h=None):
        x = self.emb(x)
        out, h = self.rnn(x, h)
        return self.fc(out), h

# ==========================================
# FONCTION D'ENTRAÎNEMENT
# ==========================================

def train_engine(m_type, loader, vocab):
    print_flush(f"\n--- Entraînement {m_type} (Layers: {NUM_LAYERS}, Hidden: {HIDDEN_DIM}) ---")
    model = PwdRNN(vocab.vs, model_type=m_type).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss(ignore_index=0)
    
    for epoch in range(EPOCHS):
        model.train()
        total_loss, correct, total_tokens = 0, 0, 0
        t_ep = time.time()
        
        for i, (x, y) in enumerate(loader):
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits, _ = model(x)
            loss = criterion(logits.transpose(1, 2), y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            
            preds = logits.argmax(-1)
            mask = (y != 0)
            correct += (preds[mask] == y[mask]).sum().item()
            total_tokens += mask.sum().item()

        avg_loss = total_loss / len(loader)
        avg_acc = (correct / total_tokens) * 100
        print_flush(f"Epoch {epoch+1:2d}/{EPOCHS} | Loss: {avg_loss:.4f} | Acc: {avg_acc:.2f}% | {time.time()-t_ep:.1f}s")
            
    return model

# ==========================================
# PHASE 3 : GÉNÉRATION & ÉVALUATION
# ==========================================

def generate_and_eval(model, vocab, count, eval_passwords):
    model.eval()
    generated = []
    with torch.no_grad():
        for _ in range(count):
            res, inp, hid = "", torch.tensor([[1]]).to(device), None
            for _j in range(20):
                out, hid = model(inp, hid)
                probs = torch.softmax(out[0, -1] / 0.8, dim=-1).cpu().detach().numpy()
                idx = np.random.choice(len(probs), p=probs)
                if idx == 2: break
                res += vocab.i2c.get(idx, "")
                inp = torch.tensor([[idx]]).to(device)
            generated.append(res)
    
    # Calcul de la couverture (Hit Rate)
    gen_set = set(generated)
    eval_set = set(eval_passwords)
    hits = gen_set.intersection(eval_set)
    return len(hits), len(gen_set)

# ==========================================
# EXECUTION
# ==========================================

if __name__ == "__main__":
    lines = read_fast(TRAIN_FILE)
    eval_lines = read_fast(EVAL_FILE)
    random.shuffle(lines)
    
    vocab = Vocab(lines)
    loader = DataLoader(PwdDataset(lines, vocab, SEQ_LEN), batch_size=BATCH_SIZE, shuffle=True)

    models_performance = {}

    for model_name in ['GRU', 'LSTM']:
        trained_model = train_engine(model_name, loader, vocab)
        
        print_flush(f"--- Évaluation immédiate de {model_name} (sur 10k générés) ---")
        nb_hits, unique_gen = generate_and_eval(trained_model, vocab, 10000, eval_lines)
        print_flush(f"   -> Hits : {nb_hits} | Unicité : {unique_gen}/10000")
        
        models_performance[model_name] = (nb_hits, trained_model)

    # Choisir le meilleur modèle basé sur les hits
    best_name = max(models_performance, key=lambda k: models_performance[k][0])
    best_model = models_performance[best_name][1]
    
    print_flush(f"\n🏆 Meilleur modèle : {best_name}. Lancement des grosses générations...")
    
    # Fonction de sauvegarde finale (fichiers demandés)
    def save_final(model, count, fname):
        print_flush(f"Génération de {fname}...")
        model.eval()
        with open(fname, "w", encoding='utf-8') as f:
            for i in range(count):
                res, inp, hid = "", torch.tensor([[1]]).to(device), None
                for _ in range(20):
                    out, hid = model(inp, hid)
                    probs = torch.softmax(out[0, -1] / 0.8, dim=-1).cpu().detach().numpy()
                    idx = np.random.choice(len(probs), p=probs)
                    if idx == 2: break
                    res += vocab.i2c.get(idx, "")
                    inp = torch.tensor([[idx]]).to(device)
                f.write(res + "\n")

    save_final(best_model, 100000, "100k.txt")
    # save_final(best_model, 1000000, "1M.txt")







# import numpy as np
# import pandas as pd
# import matplotlib.pyplot as plt
# import time
# import tensorflow as tf
# from tensorflow.keras.models import Sequential
# from tensorflow.keras.layers import LSTM, GRU, Dense, Embedding, Dropout
# from tensorflow.keras.preprocessing.text import Tokenizer
# from tensorflow.keras.preprocessing.sequence import pad_sequences
# import re

# # ==========================================
# # PHASE 1 : ANALYSE DU CORPUS
# # ==========================================

# def analyze_corpus(file_path):
#     print(f"--- Analyse du fichier : {file_path} ---")
#     with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
#         passwords = [line.strip() for line in f if line.strip()]

#     df = pd.DataFrame(passwords, columns=['password'])
    
#     # 1. Longueur moyenne
#     df['length'] = df['password'].apply(len)
#     avg_length = df['length'].mean()
#     print(f"Longueur moyenne : {avg_length:.2f}")

#     # 2. Nombre de mots redondants
#     redundant_count = df.duplicated().sum()
#     print(f"Nombre de mots redondants : {redundant_count}")

#     # 3. Analyse des types de caractères
#     def get_type(pw):
#         if pw.isalpha(): return 'Lettres uniquement'
#         if pw.isdigit(): return 'Chiffres uniquement'
#         if pw.isalnum(): return 'Alphanumérique'
#         return 'Contient caractères spéciaux'

#     df['type'] = df['password'].apply(get_type)
#     print("\nRépartition par type :")
#     print(df['type'].value_counts())

#     # 4. Graphique de distribution des longueurs
#     plt.figure(figsize=(10, 6))
#     df['length'].value_counts().sort_index().plot(kind='bar')
#     plt.title('Distribution de la taille des mots de passe')
#     plt.xlabel('Taille (n)')
#     plt.ylabel('Nombre de mots')
#     plt.show()

#     return passwords

# # ==========================================
# # PHASE 2 & 3 : SYSTÈME NEURONAL & GÉNÉRATION
# # ==========================================

# class PasswordFactory:
#     def __init__(self, corpus, seq_length=10):
#         self.corpus = corpus
#         self.seq_length = seq_length
#         self.chars = sorted(list(set("".join(corpus) + "\n")))
#         self.char_to_idx = {c: i for i, c in enumerate(self.chars)}
#         self.idx_to_char = {i: c for i, c in enumerate(self.chars)}
#         self.vocab_size = len(self.chars)

#     def prepare_data(self, limit=50000):
#         # Limitation pour l'exemple (ajuster selon votre RAM)
#         text = "\n".join(self.corpus[:limit])
#         X = []
#         y = []
#         for i in range(0, len(text) - self.seq_length):
#             X.append([self.char_to_idx[c] for c in text[i:i+self.seq_length]])
#             y.append(self.char_to_idx[text[i+self.seq_length]])
        
#         X = np.array(X)
#         y = tf.keras.utils.to_categorical(y, num_classes=self.vocab_size)
#         return X, y

#     def build_model(self, model_type='LSTM'):
#         model = Sequential()
#         model.add(Embedding(self.vocab_size, 64, input_length=self.seq_length))
        
#         if model_type == 'LSTM':
#             model.add(LSTM(128, return_sequences=True))
#             model.add(LSTM(128))
#         else: # GRU
#             model.add(GRU(128, return_sequences=True))
#             model.add(GRU(128))
            
#         model.add(Dropout(0.2))
#         model.add(Dense(self.vocab_size, activation='softmax'))
        
#         model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
#         return model

#     def train_and_measure(self, model, X, y, epochs=5):
#         print(f"\n--- Début de l'entraînement ({model.layers[1].name.upper()}) ---")
#         start_time = time.time()
        
#         history = model.fit(X, y, epochs=epochs, batch_size=128)
        
#         end_time = time.time()
#         total_time = end_time - start_time
#         print(f"Temps total d'exécution : {total_time:.2f} secondes")
#         return history

#     def generate_passwords(self, model, count, filename):
#         print(f"Génération de {count} mots de passe dans {filename}...")
#         generated = []
        
#         # On commence avec un mot de passe aléatoire du corpus comme graine
#         seed_text = self.corpus[np.random.randint(0, len(self.corpus))][:self.seq_length].ljust(self.seq_length)
        
#         with open(filename, 'w', encoding='utf-8') as f:
#             for _ in range(count):
#                 curr_pw = ""
#                 pattern = [self.char_to_idx[c] for c in seed_text]
                
#                 # Générer jusqu'à ce qu'on trouve un saut de ligne ou max 15 chars
#                 for _ in range(15):
#                     x_input = np.reshape(pattern, (1, self.seq_length))
#                     prediction = model.predict(x_input, verbose=0)
#                     idx = np.random.choice(range(self.vocab_size), p=prediction[0])
#                     char = self.idx_to_char[idx]
                    
#                     if char == "\n": break
#                     curr_pw += char
#                     pattern.append(idx)
#                     pattern = pattern[1:]
                
#                 f.write(curr_pw + "\n")
#                 if _ % (count//10) == 0: print(f"Progrès : {(_/count)*100:.0f}%")

# # ==========================================
# # EXÉCUTION DU PROJET
# # ==========================================

# # 1. Analyse
# train_data = analyze_corpus('train.txt')

# # 2. Préparation
# factory = PasswordFactory(train_data)
# X, y = factory.prepare_data(limit=20000) # Augmenter la limite pour plus de précision

# # 3. Entraînement LSTM
# model_lstm = factory.build_model(model_type='LSTM')
# factory.train_and_measure(model_lstm, X, y, epochs=10)

# # 4. Entraînement GRU
# model_gru = factory.build_model(model_type='GRU')
# factory.train_and_measure(model_gru, X, y, epochs=10)

# # 5. Génération (Exemple pour 10k)
# # Note : Pour 1M, il est conseillé d'optimiser la boucle de génération
# factory.generate_passwords(model_gru, 10000, "10k.txt")
# # factory.generate_passwords(model_gru, 100000, "100k.txt")
# # factory.generate_passwords(model_gru, 1000000, "1M.txt")




############################################"
# 

# import os
# import time
# import numpy as np
# import pandas as pd
# import matplotlib.pyplot as plt
# import tensorflow as tf
# from tensorflow.keras import layers, models, callbacks

# # --- CONFIGURATION ---
# TRAIN_FILE = 'train.txt'
# EVAL_FILE = 'eval.txt'
# SEQ_LENGTH = 10  # Fenêtre glissante
# BATCH_SIZE = 512 # Augmenté pour saturer le GPU Tesla P100
# EPOCHS = 10      # À ajuster selon tes résultats de Loss

# # --- PHASE 1 : ANALYSE DU CORPUS ---
# def analyze_corpus(file_path):
#     print(f"\n[Phase 1] Analyse de {file_path}...")
#     with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
#         passwords = [line.strip() for line in f if line.strip()]

#     df = pd.DataFrame(passwords, columns=['pwd'])
    
#     # Statistiques
#     stats = {
#         "Nombre total": len(df),
#         "Doublons": df.duplicated().sum(),
#         "Longueur Moyenne": df['pwd'].str.len().mean(),
#         "Uniquement Lettres": df['pwd'].str.isalpha().sum(),
#         "Uniquement Chiffres": df['pwd'].str.isdigit().sum(),
#     }
    
#     for k, v in stats.items():
#         print(f" - {k}: {v}")

#     # Sauvegarde du graphique (car tu es sur un cluster sans affichage direct)
#     plt.figure(figsize=(10, 5))
#     df['pwd'].str.len().value_counts().sort_index().plot(kind='bar', color='skyblue')
#     plt.title(f"Distribution des tailles - {file_path}")
#     plt.savefig('distribution_tailles.png')
#     print(" -> Graphique sauvegardé sous 'distribution_tailles.png'")
    
#     return passwords

# # --- PRÉPARATION DES DONNÉES ---
# def prepare_data(passwords):
#     text = "\n".join(passwords[:50000]) # On limite pour l'entraînement rapide
#     chars = sorted(list(set(text)))
#     char_to_idx = {c: i for i, c in enumerate(chars)}
#     idx_to_char = {i: c for i, c in enumerate(chars)}
#     vocab_size = len(chars)

#     X, y = [], []
#     for i in range(0, len(text) - SEQ_LENGTH):
#         X.append([char_to_idx[c] for c in text[i:i+SEQ_LENGTH]])
#         y.append(char_to_idx[text[i+SEQ_LENGTH]])
    
#     return np.array(X), tf.keras.utils.to_categorical(y, vocab_size), chars, char_to_idx, idx_to_char

# # --- PHASE 2 : MODÈLES (LSTM / GRU) ---
# def create_model(m_type, vocab_size):
#     model = models.Sequential([
#         layers.Embedding(vocab_size, 64, input_length=SEQ_LENGTH),
#         layers.LSTM(256) if m_type == 'LSTM' else layers.GRU(256),
#         layers.Dropout(0.2),
#         layers.Dense(vocab_size, activation='softmax')
#     ])
#     model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
#     return model

# # --- PHASE 3 : GÉNÉRATION MASSIVE (BATCH) ---
# def generate_batch(model, count, filename, chars, char_to_idx, idx_to_char, seed_data):
#     print(f"\n[Phase 3] Génération de {count} mots de passe vers {filename}...")
#     start_gen = time.time()
#     batch_size = 2048 # Génère 2048 mots de passe en parallèle sur GPU
    
#     with open(filename, 'w', encoding='utf-8') as f:
#         for _ in range(0, count, batch_size):
#             actual_batch = min(batch_size, count - _)
            
#             # Initialisation des séquences de départ
#             seeds = [seed_data[np.random.randint(len(seed_data))][:SEQ_LENGTH].rjust(SEQ_LENGTH) for i in range(actual_batch)]
#             states = np.array([[char_to_idx.get(c, 0) for c in s] for s in seeds])
            
#             generated = [""] * actual_batch
#             finished = np.zeros(actual_batch, dtype=bool)

#             for _len in range(15): # Longueur max 15
#                 preds = model.predict(states, verbose=0)
#                 for i in range(actual_batch):
#                     if finished[i]: continue
                    
#                     idx = np.random.choice(len(chars), p=preds[i])
#                     char = idx_to_char[idx]
                    
#                     if char == "\n":
#                         finished[i] = True
#                     else:
#                         generated[i] += char
#                         states[i] = np.append(states[i][1:], idx)
#                 if finished.all(): break
            
#             f.write("\n".join(generated) + "\n")
            
#     print(f" -> Terminé en {time.time() - start_gen:.2f}s")

# # --- EXÉCUTION ---
# if __name__ == "__main__":
#     train_passwords = analyze_corpus(TRAIN_FILE)
#     X, y, vocab, c2i, i2c = prepare_data(train_passwords)
    
#     for m_type in ['LSTM', 'GRU']:
#         print(f"\n=== Entraînement {m_type} ===")
#         model = create_model(m_type, len(vocab))
        
#         start_train = time.time()
#         # On utilise un callback pour suivre le temps par époque
#         history = model.fit(X, y, epochs=EPOCHS, batch_size=BATCH_SIZE, verbose=1)
#         train_time = time.time() - start_train
        
#         print(f"RESULTATS {m_type}:")
#         print(f" - Temps total : {train_time:.2f}s")
#         print(f" - Accuracy finale : {history.history['accuracy'][-1]:.4f}")
#         print(f" - Loss finale : {history.history['loss'][-1]:.4f}")

#         # On utilise le GRU pour les fichiers finaux (souvent plus rapide)
#         if m_type == 'GRU':
#             for size, name in [(10000, "10k.txt"), (100000, "100k.txt"), (1000000, "1M.txt")]:
#                 generate_batch(model, size, name, vocab, c2i, i2c, train_passwords)