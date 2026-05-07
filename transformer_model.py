#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Transformer Model for Password Generation
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
from collections import Counter
from tqdm import tqdm
import math

# ============== CONFIG ==============
class Config:
    VOCAB_SIZE = 100
    EMBEDDING_DIM = 256
    NUM_HEADS = 8
    NUM_LAYERS = 4
    FF_DIM = 1024
    MAX_LENGTH = 20
    DROPOUT = 0.1
    BATCH_SIZE = 64
    EPOCHS = 50
    LEARNING_RATE = 0.0005
    WARMUP_STEPS = 4000

config = Config()

# ============== POSITIONAL ENCODING ==============
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)
        
    def forward(self, x):
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)

# ============== TRANSFORMER MODEL ==============
class PasswordTransformer(nn.Module):
    def __init__(self, vocab_size, embedding_dim, num_heads, num_layers, ff_dim, dropout=0.1):
        super().__init__()
        
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.pos_encoder = PositionalEncoding(embedding_dim, dropout=dropout)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim,
            nhead=num_heads,
            dim_feedforward=ff_dim,
            dropout=dropout,
            batch_first=True
        )
        
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.fc = nn.Linear(embedding_dim, vocab_size)
        self.embedding_dim = embedding_dim
        
    def generate_square_subsequent_mask(self, sz):
        mask = torch.triu(torch.ones(sz, sz), diagonal=1)
        mask = mask.masked_fill(mask == 1, float('-inf'))
        return mask
    
    def forward(self, x):
        x = self.embedding(x) * math.sqrt(self.embedding_dim)
        x = self.pos_encoder(x)
        mask = self.generate_square_subsequent_mask(x.size(1)).to(x.device)
        output = self.transformer_encoder(x, mask=mask)
        return self.fc(output)

# ============== DATASET ==============
class PasswordDataset(Dataset):
    def __init__(self, passwords, vocab, seq_length):
        self.passwords = passwords
        self.vocab = vocab
        self.seq_length = seq_length
        
    def __len__(self):
        return len(self.passwords)
    
    def __getitem__(self, idx):
        password = self.passwords[idx]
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

# ============== ENTRAÎNEMENT ==============
class TransformerGenerator:
    def __init__(self):
        self.vocab = CharVocabulary()
        self.model = None
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.train_accuracy = []
        print(f"🚀 Device: {self.device}")
        
    def prepare_data(self, passwords, seq_length=20):
        passwords = [p for p in passwords if 4 <= len(p) <= 20]
        self.vocab.build(passwords)
        dataset = PasswordDataset(passwords, self.vocab, seq_length)
        return DataLoader(dataset, batch_size=config.BATCH_SIZE, shuffle=True)
    
    def create_model(self):
        self.model = PasswordTransformer(
            vocab_size=len(self.vocab),
            embedding_dim=config.EMBEDDING_DIM,
            num_heads=config.NUM_HEADS,
            num_layers=config.NUM_LAYERS,
            ff_dim=config.FF_DIM,
            dropout=config.DROPOUT
        ).to(self.device)
        return self.model
    
    def train(self, dataloader, epochs=50):
        criterion = nn.CrossEntropyLoss(ignore_index=0)
        optimizer = optim.Adam(self.model.parameters(), lr=config.LEARNING_RATE, 
                              betas=(0.9, 0.98), eps=1e-9)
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
                output = self.model(input_seq)
                output = output.view(-1, output.size(-1))
                target_seq = target_seq.view(-1)
                
                loss = criterion(output, target_seq)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()
                
                total_loss += loss.item()
                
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
                    output = self.model(input_seq)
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

# ============== MAIN ==============
if __name__ == "__main__":
    print("🔬 Transformer pour Génération de Mots de Passe")
    print("="*60)
    
    with open('train.txt', 'r', encoding='utf-8', errors='ignore') as f:
        passwords = [line.strip() for line in f if line.strip()]
    
    print(f"📊 {len(passwords)} mots de passe chargés")
    
    generator = TransformerGenerator()
    dataloader = generator.prepare_data(passwords)  # Test sur 50k d'abord
    generator.create_model()
    
    print("\n🎓 Entraînement...")
    final_loss, final_accuracy = generator.train(dataloader, epochs=30)
    
    print(f"\n✓ Accuracy Finale: {final_accuracy:.2f}%")
    
    test_passwords = generator.generate(100, temperature=1.5)
    print(f"\n📝 Exemples: {test_passwords[:5]}")