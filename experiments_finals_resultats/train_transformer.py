#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
train_transformer_optimized.py - Transformer Optimisé pour Mots de Passe
Focus: Entraînement uniquement
Génération et Coverage: scripts séparés
"""

import os
import re
import math
import json
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
import numpy as np
from pathlib import Path
from tqdm import tqdm
from collections import Counter

# ============================================================================
# ⚙️  CONFIG
# ============================================================================

CONFIG = {
    'seed': 42,
    'train_file': 'train.txt',
    'output_dir': 'results_transformer_v2',
    'seq_len': 20,
    'batch_size': 128,
    'epochs': 50,
    'lr': 0.0005,
    'warmup_steps': 2000,
    'dropout': 0.3,
    'val_split': 0.1,
    
    # Transformer
    'd_model': 128,
    'nhead': 4,
    'num_layers': 3,
    'dim_ff': 512,
    'layer_norm_eps': 1e-6,
}

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
torch.manual_seed(CONFIG['seed'])
torch.cuda.manual_seed_all(CONFIG['seed'])
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

os.makedirs(CONFIG['output_dir'], exist_ok=True)

print("=" * 80)
print("TRANSFORMER OPTIMISÉ - ENTRAÎNEMENT UNIQUEMENT")
print("=" * 80)
print(f"Device: {DEVICE}")
print(f"Config: {json.dumps(CONFIG, indent=2)}")
print("=" * 80)

# ============================================================================
# 📦 DATASET
# ============================================================================

class PasswordDataset(Dataset):
    """Dataset pour mots de passe avec padding"""
    
    def __init__(self, passwords, char2idx, seq_len=20):
        self.seq_len = seq_len
        self.char2idx = char2idx
        self.pad_idx = char2idx.get('<PAD>', 0)
        self.data = []
        
        for pwd in passwords:
            # Encoder
            ids = [self.char2idx.get(c, self.pad_idx) for c in pwd]
            
            # Truncate or pad
            if len(ids) > seq_len:
                ids = ids[:seq_len]
            else:
                ids = ids + [self.pad_idx] * (seq_len - len(ids))
            
            self.data.append(ids)
        
        self.data = torch.tensor(self.data, dtype=torch.long)
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        seq = self.data[idx]
        # Input: all but last, Target: all but first
        return seq[:-1], seq[1:]

# ============================================================================
# 🏗️  POSITIONAL ENCODING
# ============================================================================

class PositionalEncoding(nn.Module):
    """Positional encoding amélioré avec dropout"""
    
    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * 
            (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        if d_model % 2 == 1:
            pe[:, 1::2] = torch.cos(position * div_term[:-1])
        else:
            pe[:, 1::2] = torch.cos(position * div_term)
        
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)
    
    def forward(self, x):
        """
        Args:
            x: (batch_size, seq_len, d_model)
        Returns:
            x + pos_encoding: (batch_size, seq_len, d_model)
        """
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)

# ============================================================================
# 🧠  TRANSFORMER CAUSAL (CORRIGÉ!)
# ============================================================================

class TransformerPasswordModel(nn.Module):
    """Transformer causal pour génération de mots de passe"""
    
    def __init__(self, vocab_size, d_model=128, nhead=4, num_layers=3, 
                 dim_ff=512, dropout=0.3, layer_norm_eps=1e-6):
        super().__init__()
        
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.pos_encoder = PositionalEncoding(d_model, dropout)
        
        # Transformer encoder layer - SANS norm_first pour éviter le warning
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_ff,
            dropout=dropout,
            batch_first=True,
            norm_first=False,  # ← Changé à False pour éviter warning
            activation='relu',
            layer_norm_eps=layer_norm_eps
        )
        
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
            norm=nn.LayerNorm(d_model, eps=layer_norm_eps)
        )
        
        self.fc = nn.Linear(d_model, vocab_size)
        self.d_model = d_model
        self.vocab_size = vocab_size
        
        # Init weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialisation des poids"""
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
    
    def forward(self, x):
        """
        Args:
            x: (batch_size, seq_len) - must be on same device as model
        Returns:
            logits: (batch_size, seq_len, vocab_size)
        """
        seq_len = x.size(1)
        
        # ✅ CAUSAL MASK CORRECT!
        causal_mask = torch.triu(
            torch.ones(seq_len, seq_len, device=x.device, dtype=torch.bool),  # ← device=x.device
            diagonal=1
        )
        
        # Embedding + scaling
        x = self.embedding(x) * math.sqrt(self.d_model)
        
        # Position encoding
        x = self.pos_encoder(x)
        
        # Transformer
        x = self.transformer(x, mask=causal_mask)
        
        # Output
        logits = self.fc(x)
        
        return logits

# ============================================================================
# 🔄  ENTRAÎNEMENT
# ============================================================================

class WarmupScheduler(torch.optim.lr_scheduler.LambdaLR):
    """Learning rate scheduler avec warmup"""
    
    def __init__(self, optimizer, warmup_steps, total_steps):
        def lr_lambda(current_step):
            if current_step < warmup_steps:
                return float(current_step) / float(max(1, warmup_steps))
            return max(0.0, float(total_steps - current_step) / 
                      float(max(1, total_steps - warmup_steps)))
        
        super().__init__(optimizer, lr_lambda)

def train_epoch(model, loader, criterion, optimizer, device, epoch, num_epochs):
    """Entraîner une epoch"""
    model.train()
    total_loss = 0
    total_correct = 0
    total_tokens = 0
    
    pbar = tqdm(loader, desc=f"Epoch {epoch}/{num_epochs}", leave=False)
    
    for batch_idx, (x, y) in enumerate(pbar):
        # ✅ DÉPLACER SUR LE BON DEVICE
        x = x.to(device)
        y = y.to(device)
        
        # Forward
        optimizer.zero_grad()
        logits = model(x)
        
        # Loss
        loss = criterion(logits.view(-1, logits.size(-1)), y.view(-1))
        
        # Backward
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        
        # Metrics
        total_loss += loss.item()
        preds = logits.argmax(dim=-1)
        mask = y != 0
        total_correct += (preds[mask] == y[mask]).sum().item()
        total_tokens += mask.sum().item()
        
        # Progress bar
        avg_loss = total_loss / (batch_idx + 1)
        avg_acc = total_correct / max(total_tokens, 1)
        pbar.set_postfix({'loss': f'{avg_loss:.4f}', 'acc': f'{avg_acc:.4f}'})
    
    return total_loss / len(loader), total_correct / max(total_tokens, 1)

def validate(model, loader, criterion, device):
    """Valider le modèle"""
    model.eval()
    total_loss = 0
    total_correct = 0
    total_tokens = 0
    
    with torch.no_grad():
        for x, y in loader:
            # ✅ DÉPLACER SUR LE BON DEVICE
            x = x.to(device)
            y = y.to(device)
            
            logits = model(x)
            loss = criterion(logits.view(-1, logits.size(-1)), y.view(-1))
            
            total_loss += loss.item()
            preds = logits.argmax(dim=-1)
            mask = y != 0
            total_correct += (preds[mask] == y[mask]).sum().item()
            total_tokens += mask.sum().item()
    
    return total_loss / len(loader), total_correct / max(total_tokens, 1)

def train_model(model, train_loader, val_loader, device, epochs=50):
    """Entraîner le modèle avec early stopping"""
    
    # ✅ METTRE LE MODÈLE SUR LE DEVICE
    model = model.to(device)
    
    criterion = nn.CrossEntropyLoss(ignore_index=0)
    optimizer = optim.AdamW(model.parameters(), lr=CONFIG['lr'], weight_decay=1e-4)
    
    # Warmup scheduler
    total_steps = epochs * len(train_loader)
    scheduler = WarmupScheduler(
        optimizer, 
        warmup_steps=CONFIG['warmup_steps'],
        total_steps=total_steps
    )
    
    history = {
        'train_loss': [],
        'train_acc': [],
        'val_loss': [],
        'val_acc': [],
    }
    
    best_val_loss = float('inf')
    patience = 5
    patience_counter = 0
    best_epoch = 0
    
    print("\n" + "=" * 80)
    print("DÉBUT ENTRAÎNEMENT")
    print("=" * 80)
    
    for epoch in range(1, epochs + 1):
        # Train
        train_loss, train_acc = train_epoch(
            model, train_loader, criterion, optimizer, device, epoch, epochs
        )
        
        # Validate
        val_loss, val_acc = validate(model, val_loader, criterion, device)
        
        # Scheduler
        scheduler.step()
        current_lr = optimizer.param_groups[0]['lr']
        
        # History
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        
        # Print
        print(f"Epoch {epoch:3d}/{epochs}  "
              f"Train Loss: {train_loss:.4f}  Train Acc: {train_acc:.4f}  "
              f"Val Loss: {val_loss:.4f}  Val Acc: {val_acc:.4f}  "
              f"LR: {current_lr:.6f}")
        
        # Early stopping
        if val_loss < best_val_loss - 0.001:
            best_val_loss = val_loss
            best_epoch = epoch
            patience_counter = 0
            
            # Save best
            torch.save({
                'epoch': epoch,
                'model_state': model.state_dict(),
                'val_loss': val_loss,
                'val_acc': val_acc,
            }, os.path.join(CONFIG['output_dir'], 'transformer_best.pth'))
            
            print(f"  ✅ Meilleur modèle sauvegardé (val_loss={val_loss:.4f})")
        else:
            patience_counter += 1
            print(f"  ⚠️  Pas d'amélioration ({patience_counter}/{patience})")
            
            if patience_counter >= patience:
                print(f"\n🛑 Early stopping à l'epoch {epoch}")
                break
    
    print("=" * 80)
    print(f"Entraînement terminé - Meilleur epoch: {best_epoch}")
    print("=" * 80)
    
    return history, best_epoch

# ============================================================================
# 🏁  MAIN
# ============================================================================

if __name__ == "__main__":
    
    # --- Load data ---
    print("\n📥 Chargement du corpus...")
    with open(CONFIG['train_file'], 'r', encoding='utf-8', errors='ignore') as f:
        raw_passwords = [line.strip() for line in f if line.strip()]
    
    print(f"✅ {len(raw_passwords):,} mots de passe chargés")
    print(f"   Exemples: {raw_passwords[:3]}")
    
    # --- Build vocab ---
    print("\n🔤 Construction du vocabulaire...")
    all_chars = set(''.join(raw_passwords))
    chars = sorted(all_chars)
    
    char2idx = {'<PAD>': 0, '<START>': 1, '<END>': 2}
    for i, ch in enumerate(chars, start=3):
        char2idx[ch] = i
    
    idx2char = {v: k for k, v in char2idx.items()}
    vocab_size = len(char2idx)
    
    print(f"✅ Vocabulaire: {vocab_size} caractères")
    print(f"   Caractères: {chars}")
    
    # --- Create dataset ---
    print("\n📦 Création du dataset...")
    dataset = PasswordDataset(raw_passwords, char2idx, CONFIG['seq_len'])
    
    train_size = int(len(dataset) * (1 - CONFIG['val_split']))
    val_size = len(dataset) - train_size
    
    train_ds, val_ds = random_split(
        dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(CONFIG['seed'])
    )
    
    print(f"✅ Train: {len(train_ds):,}  Val: {len(val_ds):,}")
    
    # --- Create loaders ---
    train_loader = DataLoader(
        train_ds,
        batch_size=CONFIG['batch_size'],
        shuffle=True,
        num_workers=0,  # ← Changé à 0 pour éviter problèmes device
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_ds,
        batch_size=CONFIG['batch_size'],
        shuffle=False,
        num_workers=0,  # ← Changé à 0
        pin_memory=True
    )
    
    # --- Create model ---
    print("\n🧠 Création du modèle Transformer...")
    model = TransformerPasswordModel(
        vocab_size=vocab_size,
        d_model=CONFIG['d_model'],
        nhead=CONFIG['nhead'],
        num_layers=CONFIG['num_layers'],
        dim_ff=CONFIG['dim_ff'],
        dropout=CONFIG['dropout'],
        layer_norm_eps=CONFIG['layer_norm_eps']
    )
    
    num_params = sum(p.numel() for p in model.parameters())
    print(f"✅ Modèle créé - {num_params:,} paramètres")
    
    # --- Train ---
    history, best_epoch = train_model(
        model, train_loader, val_loader, DEVICE, CONFIG['epochs']
    )
    
    # --- Save final model ---
    print("\n💾 Sauvegarde du modèle final...")
    torch.save({
        'model_state': model.state_dict(),
        'vocab': char2idx,
        'idx2char': idx2char,
        'config': CONFIG,
        'best_epoch': best_epoch,
        'history': history,
    }, os.path.join(CONFIG['output_dir'], 'transformer_final.pth'))
    
    # --- Save config ---
    with open(os.path.join(CONFIG['output_dir'], 'config.json'), 'w') as f:
        json.dump(CONFIG, f, indent=2)
    
    # --- Save history ---
    with open(os.path.join(CONFIG['output_dir'], 'training_history.json'), 'w') as f:
        json.dump(history, f, indent=2)
    
    print("✅ Modèle et config sauvegardés")
    
    print("\n" + "=" * 80)
    print("✅ ENTRAÎNEMENT TERMINÉ!")
    print("=" * 80)
    print(f"Dossier résultats: {CONFIG['output_dir']}/")
    print(f"\nFichiers sauvegardés:")
    print(f"  📦 transformer_best.pth      - Meilleur modèle")
    print(f"  📦 transformer_final.pth     - Modèle final")
    print(f"  ⚙️  config.json               - Configuration")
    print(f"  📊 training_history.json     - Historique d'entraînement")
    print(f"\nUtilisez transformer_best.pth ou transformer_final.pth avec votre script de génération")
    print("=" * 80)