#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Phase 1 : Analyse du corpus de mots de passe
Extraction d'indicateurs statistiques pour optimiser le système neuronal
"""

import os
import re
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter, defaultdict
from config1 import TRAIN_FILE, EVAL_FILE, OUTPUT_DIR

class CorpusAnalyzer:
    def __init__(self, train_file, eval_file):
        self.train_file = train_file
        self.eval_file = eval_file
        self.train_passwords = []
        self.eval_passwords = []
        self.all_passwords = []
        
    def load_data(self):
        """Charge les fichiers de mots de passe"""
        print(" Chargement des données...")
        
        with open(self.train_file, 'r', encoding='utf-8', errors='ignore') as f:
            self.train_passwords = [line.strip() for line in f if line.strip()]
        
        with open(self.eval_file, 'r', encoding='utf-8', errors='ignore') as f:
            self.eval_passwords = [line.strip() for line in f if line.strip()]
        
        self.all_passwords = self.train_passwords + self.eval_passwords
        
        print(f" Train: {len(self.train_passwords)} mots de passe")
        print(f" Eval: {len(self.eval_passwords)} mots de passe")
        print(f" Total: {len(self.all_passwords)} mots de passe")
        
    def analyze_length(self):
        """Analyse la longueur des mots de passe"""
        print("\n Analyse des longueurs...")
        
        lengths = [len(p) for p in self.all_passwords]
        
        stats = {
            'min_length': min(lengths),
            'max_length': max(lengths),
            'mean_length': np.mean(lengths),
            'median_length': np.median(lengths),
            'std_length': np.std(lengths)
        }
        
        print(f"  Min: {stats['min_length']}")
        print(f"  Max: {stats['max_length']}")
        print(f"  Moyenne: {stats['mean_length']:.2f}")
        print(f"  Médiane: {stats['median_length']}")
        
        return stats, lengths
    
    def plot_length_distribution(self, lengths):
        """Graphique de distribution des longueurs"""
        plt.figure(figsize=(12, 6))
        
        length_counts = Counter(lengths)
        x = sorted(length_counts.keys())
        y = [length_counts[i] for i in x]
        
        plt.bar(x, y, color='steelblue', alpha=0.7)
        plt.xlabel('Longueur du mot de passe')
        plt.ylabel('Nombre de mots de passe')
        plt.title('Distribution des longueurs de mots de passe')
        plt.grid(axis='y', alpha=0.3)
        
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        plt.savefig(f'{OUTPUT_DIR}/length_distribution.png', dpi=300, bbox_inches='tight')
        plt.close()
        print(f" Graphique sauvegardé: {OUTPUT_DIR}/length_distribution.png")
    
    def analyze_character_types(self):
        """Analyse les types de caractères utilisés"""
        print("\n Analyse des types de caractères...")
        
        categories = {
            'letters_only': 0,
            'digits_only': 0,
            'special_only': 0,
            'letters_digits': 0,
            'letters_special': 0,
            'digits_special': 0,
            'all_types': 0
        }
        
        for pwd in self.all_passwords:
            has_letter = bool(re.search(r'[a-zA-Z]', pwd))
            has_digit = bool(re.search(r'[0-9]', pwd))
            has_special = bool(re.search(r'[^a-zA-Z0-9]', pwd))
            
            if has_letter and has_digit and has_special:
                categories['all_types'] += 1
            elif has_letter and has_digit:
                categories['letters_digits'] += 1
            elif has_letter and has_special:
                categories['letters_special'] += 1
            elif has_digit and has_special:
                categories['digits_special'] += 1
            elif has_letter:
                categories['letters_only'] += 1
            elif has_digit:
                categories['digits_only'] += 1
            elif has_special:
                categories['special_only'] += 1
        
        for cat, count in categories.items():
            percentage = (count / len(self.all_passwords)) * 100
            print(f"  {cat}: {count} ({percentage:.2f}%)")
        
        return categories
    
    def plot_character_types(self, categories):
        """Graphique des types de caractères"""
        plt.figure(figsize=(10, 6))
        
        labels = [k.replace('_', ' ').title() for k in categories.keys()]
        values = list(categories.values())
        
        plt.pie(values, labels=labels, autopct='%1.1f%%', startangle=90)
        plt.title('Répartition des types de caractères')
        plt.axis('equal')
        
        plt.savefig(f'{OUTPUT_DIR}/character_types.png', dpi=300, bbox_inches='tight')
        plt.close()
        print(f" Graphique sauvegardé: {OUTPUT_DIR}/character_types.png")
    
    def analyze_redundancy(self):
        """Analyse la redondance des mots de passe"""
        print("\n Analyse de redondance...")
        
        unique_train = set(self.train_passwords)
        unique_eval = set(self.eval_passwords)
        unique_all = set(self.all_passwords)
        
        redundancy_train = len(self.train_passwords) - len(unique_train)
        redundancy_eval = len(self.eval_passwords) - len(unique_eval)
        redundancy_all = len(self.all_passwords) - len(unique_all)
        
        overlap = unique_train.intersection(unique_eval)
        
        stats = {
            'unique_train': len(unique_train),
            'unique_eval': len(unique_eval),
            'unique_all': len(unique_all),
            'redundancy_train': redundancy_train,
            'redundancy_eval': redundancy_eval,
            'redundancy_all': redundancy_all,
            'overlap_train_eval': len(overlap)
        }
        
        print(f"  Unique Train: {stats['unique_train']}")
        print(f"  Unique Eval: {stats['unique_eval']}")
        print(f"  Redondance Train: {stats['redundancy_train']}")
        print(f"  Redondance Eval: {stats['redundancy_eval']}")
        print(f"  Overlap Train/Eval: {stats['overlap_train_eval']}")
        
        return stats
    
    def analyze_character_frequency(self):
        """Analyse la fréquence des caractères"""
        print("\n Analyse de fréquence des caractères...")
        
        all_chars = ''.join(self.all_passwords)
        char_freq = Counter(all_chars)
        
        # Top 20 caractères
        top_20 = char_freq.most_common(20)
        
        for char, count in top_20:
            display_char = repr(char) if char in [' ', '\n', '\t'] else char
            print(f"  '{display_char}': {count} ({(count/len(all_chars))*100:.2f}%)")
        
        return char_freq
    
    def plot_character_frequency(self, char_freq):
        """Graphique de fréquence des caractères"""
        plt.figure(figsize=(14, 6))
        
        top_30 = char_freq.most_common(30)
        chars = [repr(c) if c in [' ', '\n', '\t'] else c for c, _ in top_30]
        counts = [c for _, c in top_30]
        
        plt.bar(range(len(chars)), counts, color='coral', alpha=0.7)
        plt.xticks(range(len(chars)), chars, rotation=45)
        plt.xlabel('Caractère')
        plt.ylabel('Fréquence')
        plt.title('Top 30 des caractères les plus fréquents')
        plt.grid(axis='y', alpha=0.3)
        
        plt.savefig(f'{OUTPUT_DIR}/character_frequency.png', dpi=300, bbox_inches='tight')
        plt.close()
        print(f" Graphique sauvegardé: {OUTPUT_DIR}/character_frequency.png")
    
    def analyze_patterns(self):
        """Analyse les motifs communs"""
        print("\n Analyse des motifs...")
        
        patterns = {
            'starts_with_digit': 0,
            'ends_with_digit': 0,
            'starts_with_letter': 0,
            'ends_with_letter': 0,
            'contains_year': 0,
            'contains_sequence': 0
        }
        
        year_pattern = re.compile(r'(19|20)\d{2}')
        sequence_patterns = ['123', 'abc', 'qwerty', 'password', 'admin']
        
        for pwd in self.all_passwords:
            if pwd and pwd[0].isdigit():
                patterns['starts_with_digit'] += 1
            if pwd and pwd[-1].isdigit():
                patterns['ends_with_digit'] += 1
            if pwd and pwd[0].isalpha():
                patterns['starts_with_letter'] += 1
            if pwd and pwd[-1].isalpha():
                patterns['ends_with_letter'] += 1
            if year_pattern.search(pwd):
                patterns['contains_year'] += 1
            if any(seq in pwd.lower() for seq in sequence_patterns):
                patterns['contains_sequence'] += 1
        
        for pattern, count in patterns.items():
            percentage = (count / len(self.all_passwords)) * 100
            print(f"  {pattern}: {count} ({percentage:.2f}%)")
        
        return patterns
    
    def generate_report(self):
        """Génère un rapport complet d'analyse"""
        print("\n" + "="*60)
        print(" RAPPORT D'ANALYSE DU CORPUS")
        print("="*60)
        
        self.load_data()
        length_stats, lengths = self.analyze_length()
        self.plot_length_distribution(lengths)
        
        char_types = self.analyze_character_types()
        self.plot_character_types(char_types)
        
        redundancy_stats = self.analyze_redundancy()
        char_freq = self.analyze_character_frequency()
        self.plot_character_frequency(char_freq)
        
        patterns = self.analyze_patterns()
        
        # Sauvegarde du rapport
        report = {
            'length_stats': length_stats,
            'character_types': char_types,
            'redundancy_stats': redundancy_stats,
            'patterns': patterns,
            'vocab_size': len(char_freq)
        }
        
        import json
        with open(f'{OUTPUT_DIR}/analysis_report.json', 'w') as f:
            json.dump(report, f, indent=2)
        
        print(f"\n Rapport sauvegardé: {OUTPUT_DIR}/analysis_report.json")
        print("="*60)
        
        return report


if __name__ == "__main__":
    analyzer = CorpusAnalyzer(TRAIN_FILE, EVAL_FILE)
    report = analyzer.generate_report()