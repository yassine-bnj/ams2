#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
generate.py - Generation autonome de mots de passe
Usage :
    # Generer 10 000 mots de passe avec le modele LSTM
    python generate.py --model results_full_version1/lstm_full.pth --n 10000

    # Generer 100 000 mots de passe avec le modele GRU
    python generate.py --model results_full_version1/gru_full.pth --n 100000

    # Generer 1 000 000 de mots de passe
    python generate.py --model results_full_version1/gru_full.pth --n 1000000
"""

import argparse
import os
import time
import torch
import torch.nn as nn
from tqdm import tqdm

# ── Arguments ──────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument('--model',       required=True,          help='Chemin vers le fichier .pth')
parser.add_argument('--n',           type=int, default=10000,help='Nombre de mots de passe a generer')
parser.add_argument('--output',      default=None,           help='Fichier de sortie (defaut: auto)')
parser.add_argument('--temperature', type=float, default=1.2,help='Temperature de generation')
parser.add_argument('--max_length',  type=int, default=30,   help='Longueur maximale d un mot de passe')
parser.add_argument('--min_length',  type=int, default=4,    help='Longueur minimale d un mot de passe')
args = parser.parse_args()

TEMPERATURE = args.temperature
MAX_LENGTH  = args.max_length
MIN_LENGTH  = args.min_length

# ── Vocabulaire ───────────────────────────────────────────────────────────────
# Le .pth a ete converti pour stocker les dictionnaires bruts (vocab_c2i,
# vocab_i2c) au lieu de l'objet Vocab complet. On reconstruit l'objet
# Vocab ici a partir de ces dictionnaires.
from collections import Counter

class Vocab:
    def __init__(self):
        self.c2i = {'<PAD>': 0, '<START>': 1, '<END>': 2}
        self.i2c = {0: '<PAD>', 1: '<START>', 2: '<END>'}

    def encode(self, pwd):
        return [self.c2i.get(c, 0) for c in pwd]

    def decode(self, ids):
        skip = {0, 1, 2}
        return ''.join(self.i2c[i] for i in ids if i not in skip and i in self.i2c)

    def __len__(self):
        return len(self.c2i)

# ── Modeles (doivent etre identiques a train.py) ───────────────────────────────
class LSTMModel(nn.Module):
    def __init__(self, vs, embedding_dim, hidden_dim, num_layers, dropout):
        super().__init__()
        self.emb  = nn.Embedding(vs, embedding_dim, padding_idx=0)
        self.lstm = nn.LSTM(embedding_dim, hidden_dim, num_layers,
                            batch_first=True, dropout=dropout)
        self.fc   = nn.Linear(hidden_dim, vs)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, h=None):
        o, h = self.lstm(self.drop(self.emb(x)), h)
        return self.fc(self.drop(o)), h

class GRUModel(nn.Module):
    def __init__(self, vs, embedding_dim, hidden_dim, num_layers, dropout):
        super().__init__()
        self.emb = nn.Embedding(vs, embedding_dim, padding_idx=0)
        self.gru = nn.GRU(embedding_dim, hidden_dim, num_layers,
                          batch_first=True, dropout=dropout)
        self.fc  = nn.Linear(hidden_dim, vs)
        self.drop= nn.Dropout(dropout)

    def forward(self, x, h=None):
        o, h = self.gru(self.drop(self.emb(x)), h)
        return self.fc(self.drop(o)), h

# ── Chargement du modele ───────────────────────────────────────────────────────
print(f"\nChargement du modele : {args.model}", flush=True)
device    = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device : {device}", flush=True)

# Chargement du checkpoint complet (poids + vocab + metadonnees)
checkpoint = torch.load(args.model, map_location=device)

# Reconstruction du vocab depuis les dictionnaires bruts
vocab      = Vocab()
vocab.c2i  = checkpoint['vocab_c2i']
vocab.i2c  = {int(k): v for k, v in checkpoint['vocab_i2c'].items()}

model_name = checkpoint['model']
best_epoch = checkpoint['best_epoch']
best_loss  = checkpoint['best_val_loss']

print(f"  Modele     : {model_name}", flush=True)
print(f"  Meilleur epoch : {best_epoch}", flush=True)
print(f"  Val loss   : {best_loss:.4f}", flush=True)
print(f"  Vocabulaire: {len(vocab)} caracteres", flush=True)

# Reconstruction du modele avec les bons hyperparametres
# On deduit les dimensions depuis les poids sauvegardes
state = checkpoint['state']

# Detecter automatiquement les dimensions depuis le state_dict
embedding_dim = state['emb.weight'].shape[1]
hidden_dim    = state['fc.weight'].shape[1]
vocab_size    = state['emb.weight'].shape[0]

# Detecter le nombre de couches
if model_name == 'LSTM':
    num_layers = sum(1 for k in state if k.startswith('lstm.weight_hh'))
    model      = LSTMModel(vocab_size, embedding_dim, hidden_dim, num_layers, dropout=0.2)
else:
    num_layers = sum(1 for k in state if k.startswith('gru.weight_hh'))
    model      = GRUModel(vocab_size, embedding_dim, hidden_dim, num_layers, dropout=0.2)

model.load_state_dict(state)
model = model.to(device)
model.eval()

print(f"  Embedding  : {embedding_dim}", flush=True)
print(f"  Hidden dim : {hidden_dim}", flush=True)
print(f"  Nb couches : {num_layers}", flush=True)

# ── Nom du fichier de sortie ───────────────────────────────────────────────────
if args.output is None:
    # Nom automatique : generated_lstm_100k.txt, generated_gru_1M.txt ...
    if args.n >= 1_000_000:
        suffix = f"{args.n // 1_000_000}M"
    elif args.n >= 1_000:
        suffix = f"{args.n // 1_000}k"
    else:
        suffix = str(args.n)
    output_path = os.path.join(
        os.path.dirname(args.model),
        f"generated_{model_name.lower()}_{suffix}.txt"
    )
else:
    output_path = args.output

print(f"\n  Sortie     : {output_path}", flush=True)
print(f"  A generer  : {args.n:,} mots de passe", flush=True)
print(f"  Temperature: {TEMPERATURE}", flush=True)

# ── Generation ─────────────────────────────────────────────────────────────────
def generate(model, vocab, device, n):
    # Generation auto-regressive : on donne START au modele, il predit
    # le prochain caractere, on le redonne, etc. jusqu'a END ou MAX_LENGTH.
    # Les mots trop courts (< MIN_LENGTH) sont rejetes.
    # Sauvegarde par batch de 10 000 pour ne pas tout garder en memoire.

    results     = []
    attempts    = 0
    saved_total = 0
    t0          = time.time()
    pbar        = tqdm(total=n, desc=f'  Generation {model_name}')

    # Ouverture du fichier en mode append pour ecrire par batch
    with open(output_path, 'w', encoding='utf-8') as f_out:

        with torch.no_grad():
            while saved_total < n and attempts < n * 10:
                attempts += 1

                # Initialisation avec le token START (indice 1)
                inp = torch.tensor([[1]], dtype=torch.long).to(device)
                h   = None   # Etat cache vide au debut
                ids = []

                for _ in range(MAX_LENGTH):
                    out, h = model(inp, h)

                    # Temperature : controle la diversite de la generation
                    probs = torch.softmax(out[0, -1, :] / TEMPERATURE, dim=0)

                    # Tirage aleatoire pondere (pas le max -> diversite)
                    idx = torch.multinomial(probs, 1).item()

                    if idx in (0, 2): break   # PAD ou END -> mot termine
                    if idx == 1:              # START -> on ignore
                        inp = torch.tensor([[idx]], dtype=torch.long).to(device)
                        continue

                    ids.append(idx)
                    inp = torch.tensor([[idx]], dtype=torch.long).to(device)

                pwd = vocab.decode(ids)
                if len(pwd) >= MIN_LENGTH:
                    results.append(pwd)
                    pbar.update(1)

                # Sauvegarde par batch de 10 000 pour economiser la memoire
                # Indispensable pour la generation de 1M de mots de passe
                if len(results) >= 10_000:
                    for pwd in results:
                        f_out.write(pwd + '\n')
                    saved_total += len(results)
                    results = []

                    # Affichage de progression toutes les 10 000 sauvegardes
                    elapsed = time.time() - t0
                    speed   = saved_total / elapsed
                    remaining = (n - saved_total) / speed if speed > 0 else 0
                    tqdm.write(f"  Sauvegarde : {saved_total:,}/{n:,}  "
                               f"Vitesse : {speed:.0f} mots/s  "
                               f"Reste : {remaining/60:.1f} min")

        # Sauvegarde du dernier batch (inferieur a 10 000)
        if results:
            for pwd in results:
                f_out.write(pwd + '\n')
            saved_total += len(results)

    pbar.close()
    return saved_total

# ── Lancement ──────────────────────────────────────────────────────────────────
print(f"\n{'=' * 60}", flush=True)
print(f"  GENERATION {model_name} -- {args.n:,} mots de passe", flush=True)
print(f"{'=' * 60}", flush=True)

t0    = time.time()
total = generate(model, vocab, device, args.n)
duree = time.time() - t0

print(f"\n{'=' * 60}", flush=True)
print(f"  Termine !", flush=True)
print(f"  Mots generes : {total:,}", flush=True)
print(f"  Fichier      : {output_path}", flush=True)
print(f"  Duree        : {duree/60:.1f} min", flush=True)
print(f"  Vitesse      : {total/duree:.0f} mots/s", flush=True)
print(f"{'=' * 60}\n", flush=True)