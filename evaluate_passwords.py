#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
evaluate_passwords.py - Evaluation complete + Graphiques comparatifs
Usage:
    # Evaluation seule
    python evaluate_passwords.py --generated generated_lstm.txt
                                 --train train.txt --eval eval.txt --model LSTM

    # Evaluation + graphiques comparatifs (necessite les deux modeles)
    python evaluate_passwords.py --generated generated_lstm.txt
                                 --train train.txt --eval eval.txt --model LSTM
                                 --gru generated_gru.txt
                                 --graphs graphs/
"""

import argparse
import re
import json
import os
from collections import Counter

parser = argparse.ArgumentParser()
parser.add_argument('--generated', required=True)
parser.add_argument('--train',     required=True)
parser.add_argument('--eval',      required=True)
parser.add_argument('--model',     default='Model')
parser.add_argument('--top',       type=int, default=20)
parser.add_argument('--gru',       default=None, help='Fichier GRU genere (pour graphiques)')
parser.add_argument('--graphs',    default='graphs', help='Dossier de sortie des graphiques')
args = parser.parse_args()

MODEL = args.model
SEP   = "=" * 60
LINE  = "-" * 60

def load(path):
    with open(path, 'r', encoding='utf-8', errors='ignore') as f:
        return [l.strip() for l in f if l.strip()]

print("Chargement des fichiers...", flush=True)
generated = load(args.generated)
train     = load(args.train)
eval_set  = set(load(args.eval))
print("OK", flush=True)

results = {}

# ============================================================
# 1. METRIQUES DE BASE
# ============================================================
print("\n" + SEP, flush=True)
print("  EVALUATION -- " + MODEL, flush=True)
print("  Fichier : " + args.generated, flush=True)
print("  Mots generes : " + str(len(generated)), flush=True)
print(SEP, flush=True)

print("\n" + LINE, flush=True)
print("  1. METRIQUES DE BASE", flush=True)
print(LINE, flush=True)

total        = len(generated)
unique       = len(set(generated))
lengths      = [len(p) for p in generated]
avg_len      = sum(lengths) / total
min_len      = min(lengths)
max_len      = max(lengths)
only_digits  = sum(1 for p in generated if p.isdigit())
only_letters = sum(1 for p in generated if p.isalpha())
mixed        = sum(1 for p in generated if re.search(r'[a-zA-Z]', p) and re.search(r'[0-9]', p))
has_special  = sum(1 for p in generated if re.search(r'[^a-zA-Z0-9]', p))

print("  Total genere       : " + str(total), flush=True)
print("  Unique             : " + str(unique) + "  (" + str(round(unique/total*100, 1)) + "%)", flush=True)
print("  Longueur moyenne   : " + str(round(avg_len, 2)), flush=True)
print("  Longueur min/max   : " + str(min_len) + " / " + str(max_len), flush=True)
print("  100% chiffres      : " + str(only_digits) + "  (" + str(round(only_digits/total*100, 1)) + "%)", flush=True)
print("  100% lettres       : " + str(only_letters) + "  (" + str(round(only_letters/total*100, 1)) + "%)", flush=True)
print("  Lettres+chiffres   : " + str(mixed) + "  (" + str(round(mixed/total*100, 1)) + "%)", flush=True)
print("  Avec speciaux      : " + str(has_special) + "  (" + str(round(has_special/total*100, 1)) + "%)", flush=True)

train_only_digits  = sum(1 for p in train if p.isdigit())
train_only_letters = sum(1 for p in train if p.isalpha())
train_mixed        = sum(1 for p in train if re.search(r'[a-zA-Z]', p) and re.search(r'[0-9]', p))
train_avg_len      = sum(len(p) for p in train) / len(train)

print("\n  --- Reference train ---", flush=True)
print("  Longueur moyenne   : " + str(round(train_avg_len, 2)), flush=True)
print("  100% chiffres      : " + str(round(train_only_digits/len(train)*100, 1)) + "%", flush=True)
print("  100% lettres       : " + str(round(train_only_letters/len(train)*100, 1)) + "%", flush=True)
print("  Lettres+chiffres   : " + str(round(train_mixed/len(train)*100, 1)) + "%", flush=True)

results['base'] = {
    'total': total, 'unique': unique,
    'pct_unique':  round(unique/total*100, 2),
    'avg_length':  round(avg_len, 2),
    'pct_digits':  round(only_digits/total*100, 2),
    'pct_letters': round(only_letters/total*100, 2),
    'pct_mixed':   round(mixed/total*100, 2),
}

# ============================================================
# 2. TAUX DE COUVERTURE
# ============================================================
print("\n" + LINE, flush=True)
print("  2. TAUX DE COUVERTURE (eval.txt)", flush=True)
print(LINE, flush=True)

# Nettoyage du \ final dans eval_set (chaque ligne du fichier eval se termine par \)
# Exemple : "password123\" -> "password123"
eval_set_clean = {pwd.rstrip('\\') for pwd in eval_set}

gen_set  = set(generated)
matches  = gen_set & eval_set_clean
coverage = len(matches) / len(eval_set_clean) * 100 if eval_set_clean else 0

print("  Mots dans eval.txt : " + str(len(eval_set_clean)), flush=True)
print("  Mots retrouves     : " + str(len(matches)), flush=True)
print("  Taux de couverture : " + str(round(coverage, 2)) + "%", flush=True)
if matches:
    print("  Exemples retrouves : " + str(list(matches)[:5]), flush=True)

results['coverage'] = {
    'eval_size':     len(eval_set_clean),
    'matches':       len(matches),
    'coverage_rate': round(coverage, 2),
}

# ============================================================
# 3. SEQUENCES TRIVIALES
# ============================================================
print("\n" + LINE, flush=True)
print("  3. SEQUENCES TRIVIALES", flush=True)
print(LINE, flush=True)

TRIVIAL_EXACT = {
    '123456','12345678','123456789','1234567890',
    'password','password1','passwd','pass',
    'azerty','qwerty','qwertyuiop',
    'aaaaaa','aaaaaaa','111111','000000',
    'abc123','iloveyou','welcome','monkey',
    'dragon','master','sunshine','princess',
    '123123','654321','letmein','football',
}

def is_trivial_pattern(pwd):
    chars = [ord(c) for c in pwd.lower()]
    if len(pwd) >= 4:
        diffs = [chars[i+1] - chars[i] for i in range(len(chars)-1)]
        if all(d == 1  for d in diffs): return 'suite_croissante'
        if all(d == -1 for d in diffs): return 'suite_decroissante'
        if all(d == 0  for d in diffs): return 'repetition'
    for k in ['azerty','qwerty','azertyuiop','qwertyuiop','abcdef']:
        if k in pwd.lower(): return 'clavier'
    return None

trivial_exact   = [p for p in generated if p.lower() in TRIVIAL_EXACT]
trivial_pattern = [(p, is_trivial_pattern(p)) for p in generated if is_trivial_pattern(p)]
total_trivial   = len(set([p for p in trivial_exact] + [p for p,_ in trivial_pattern]))

print("  Mots triviaux exacts   : " + str(len(trivial_exact)) + "  (" + str(round(len(trivial_exact)/total*100, 2)) + "%)", flush=True)
print("  Mots pattern trivial   : " + str(len(trivial_pattern)) + "  (" + str(round(len(trivial_pattern)/total*100, 2)) + "%)", flush=True)
print("  Total triviaux         : " + str(total_trivial) + "  (" + str(round(total_trivial/total*100, 2)) + "%)", flush=True)

if trivial_exact:
    print("\n  Top mots triviaux exacts :", flush=True)
    for pwd, cnt in Counter(trivial_exact).most_common(args.top):
        print("    " + pwd.ljust(20) + " x" + str(cnt), flush=True)

if trivial_pattern:
    print("\n  Exemples patterns triviaux :", flush=True)
    seen = set()
    for pwd, ptype in trivial_pattern[:10]:
        if ptype not in seen:
            print("    [" + ptype + "] " + pwd, flush=True)
            seen.add(ptype)

results['trivial'] = {
    'trivial_exact':   len(trivial_exact),
    'trivial_pattern': len(trivial_pattern),
    'total_trivial':   total_trivial,
    'pct_trivial':     round(total_trivial/total*100, 2),
}

# ============================================================
# 4. PATTERNS REALISTES
# ============================================================
print("\n" + LINE, flush=True)
print("  4. PATTERNS REALISTES", flush=True)
print(LINE, flush=True)

PATTERNS = {
    'mot_annee':      r'^[a-zA-Z]{3,}(19|20)\d{2}$',
    'mot_chiffres':   r'^[a-zA-Z]{3,}\d{1,4}$',
    'chiffres_mot':   r'^\d{1,4}[a-zA-Z]{3,}$',
    'majuscule_init': r'^[A-Z][a-z]{2,}\d+$',
    'mot_special':    r'^[a-zA-Z]{3,}[^a-zA-Z0-9]+\d*$',
    'double_mot':     r'^[a-zA-Z]{3,}[a-zA-Z]{3,}\d*$',
    'leetspeak':      r'.*[3@0\$1!].*',
}
LABELS = {
    'mot_annee':      'Mot + annee      (ex: thomas1995)',
    'mot_chiffres':   'Mot + chiffres   (ex: sunny05)',
    'chiffres_mot':   'Chiffres + mot   (ex: 99love)',
    'majuscule_init': 'Majuscule init   (ex: Thomas95)',
    'mot_special':    'Mot + special    (ex: love!)',
    'double_mot':     'Double mot       (ex: sunflower)',
    'leetspeak':      'Leetspeak        (ex: p4ssword)',
}

pattern_counts = {}
for name, pat in PATTERNS.items():
    pattern_counts[name] = len([p for p in generated if re.match(pat, p)])

total_realistic = sum(pattern_counts.values())

print("  Patterns detectes :\n", flush=True)
for name, cnt in pattern_counts.items():
    print("    " + LABELS[name] + " : " + str(cnt) + "  (" + str(round(cnt/total*100, 1)) + "%)", flush=True)
print("\n  Total avec pattern realiste : " + str(total_realistic) + "  (" + str(round(total_realistic/total*100, 1)) + "%)", flush=True)

print("\n  Exemples par pattern :", flush=True)
for name, pat in PATTERNS.items():
    examples = [p for p in generated if re.match(pat, p)][:3]
    if examples:
        print("    [" + name + "] " + str(examples), flush=True)

results['patterns'] = {
    'counts':          pattern_counts,
    'total_realistic': total_realistic,
    'pct_realistic':   round(total_realistic/total*100, 2),
}

# ============================================================
# 5. SCORE GLOBAL
# ============================================================
print("\n" + LINE, flush=True)
print("  5. SCORE GLOBAL DE QUALITE", flush=True)
print(LINE, flush=True)

score_unicite     = min(results['base']['pct_unique'], 100) * 0.25
score_longueur    = max(0, 100 - abs(avg_len - 7.60) * 10) * 0.15
score_types       = max(0, 100 - abs(results['base']['pct_mixed'] - 51.9) * 1.5
                            - abs(results['base']['pct_letters'] - 34.8)) * 0.25
score_non_trivial = (100 - results['trivial']['pct_trivial']) * 0.20
score_realiste    = min(results['patterns']['pct_realistic'], 60) / 60 * 100 * 0.15
score_total       = score_unicite + score_longueur + score_types + score_non_trivial + score_realiste

print("  Unicite           : " + str(round(score_unicite, 1))     + "/25", flush=True)
print("  Longueur          : " + str(round(score_longueur, 1))    + "/15", flush=True)
print("  Types caracteres  : " + str(round(score_types, 1))       + "/25", flush=True)
print("  Non-trivialite    : " + str(round(score_non_trivial, 1)) + "/20", flush=True)
print("  Patterns realistes: " + str(round(score_realiste, 1))    + "/15", flush=True)
print("  " + "-"*30, flush=True)
print("  SCORE TOTAL [" + MODEL + "] : " + str(round(score_total, 1)) + "/100", flush=True)

grade = "Excellent" if score_total >= 80 else "Bon" if score_total >= 65 else "Correct" if score_total >= 50 else "A ameliorer"
print("  Appreciation      : " + grade, flush=True)

results['score'] = {'total': round(score_total, 1), 'grade': grade}

# ============================================================
# SAUVEGARDE JSON
# ============================================================
output_json = os.path.splitext(args.generated)[0] + '_eval_' + MODEL + '.json'
with open(output_json, 'w', encoding='utf-8') as f:
    json.dump({'model': MODEL, 'file': args.generated, **results}, f, indent=2, ensure_ascii=False)
print("\n  Resultats sauvegardes : " + output_json, flush=True)
print("\n" + SEP + "\n", flush=True)

# ============================================================
# 6. GRAPHIQUES COMPARATIFS (optionnel -- necessite --gru)
# ============================================================
if args.gru is None:
    print("INFO : Graphiques non generes.", flush=True)
    print("       Ajoute --gru <fichier_gru.txt> pour les generer.", flush=True)
else:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np

    os.makedirs(args.graphs, exist_ok=True)

    print(LINE, flush=True)
    print("  6. GRAPHIQUES COMPARATIFS", flush=True)
    print(LINE, flush=True)
    print("  Chargement GRU : " + args.gru, flush=True)

    gru  = load(args.gru)
    lstm = generated   # le fichier --generated est toujours le LSTM

    plt.rcParams.update({
        'font.family':       'DejaVu Sans',
        'axes.spines.top':   False,
        'axes.spines.right': False,
        'axes.grid':         True,
        'grid.alpha':        0.3,
        'grid.linestyle':    '--',
        'font.size':         11,
    })
    C_TRAIN = '#1B3A5C'
    C_LSTM  = '#2E74B5'
    C_GRU   = '#1A7A6E'
    ALPHA   = 0.85

    # ── Graphique 1 : Distribution des longueurs ──────────────
    print("  Graphique 1 : Distribution des longueurs...", flush=True)

    def length_pct(pwds, lr):
        c = Counter(len(p) for p in pwds)
        t = sum(c.values())
        return [c.get(l, 0) / t * 100 for l in lr]

    lr = range(1, 21)
    x  = np.arange(len(lr))
    w  = 0.27

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.bar(x - w, length_pct(train, lr), width=w, color=C_TRAIN, alpha=ALPHA, label='Train (reference)')
    ax.bar(x,     length_pct(lstm,  lr), width=w, color=C_LSTM,  alpha=ALPHA, label='LSTM genere')
    ax.bar(x + w, length_pct(gru,   lr), width=w, color=C_GRU,   alpha=ALPHA, label='GRU genere')
    ax.set_xticks(x)
    ax.set_xticklabels(list(lr), fontsize=10)
    ax.set_xlabel('Longueur du mot de passe', fontsize=12)
    ax.set_ylabel('Proportion (%)', fontsize=12)
    ax.set_title('Distribution des longueurs\nTrain vs LSTM vs GRU (10 000 mots generes)', fontsize=13, fontweight='bold', pad=12)
    ax.legend(fontsize=11)
    for container in ax.containers:
        for bar in container:
            h = bar.get_height()
            if h > 3:
                ax.text(bar.get_x() + bar.get_width()/2., h + 0.15,
                        str(round(h, 1)) + '%', ha='center', va='bottom', fontsize=7)
    plt.tight_layout()
    out1 = os.path.join(args.graphs, 'cmp_lengths.png')
    plt.savefig(out1, dpi=150, bbox_inches='tight')
    plt.close()
    print("  Sauvegarde : " + out1, flush=True)

    # ── Graphique 2 : Types de caracteres ─────────────────────
    print("  Graphique 2 : Repartition des types...", flush=True)

    def type_pct(pwds):
        n = len(pwds)
        return [
            sum(1 for p in pwds if p.isalpha())                                                   / n * 100,
            sum(1 for p in pwds if p.isdigit())                                                   / n * 100,
            sum(1 for p in pwds if re.search(r'[a-zA-Z]', p) and re.search(r'[0-9]', p))         / n * 100,
            sum(1 for p in pwds if re.search(r'[^a-zA-Z0-9]', p))                                / n * 100,
        ]

    categories = ['Lettres\nseulement', 'Chiffres\nseulement', 'Lettres +\nChiffres', 'Avec\nSpeciaux']
    x = np.arange(len(categories))

    fig, ax = plt.subplots(figsize=(10, 5))
    bars1 = ax.bar(x - w, type_pct(train), width=w, color=C_TRAIN, alpha=ALPHA, label='Train (reference)')
    bars2 = ax.bar(x,     type_pct(lstm),  width=w, color=C_LSTM,  alpha=ALPHA, label='LSTM genere')
    bars3 = ax.bar(x + w, type_pct(gru),   width=w, color=C_GRU,   alpha=ALPHA, label='GRU genere')
    for bars in [bars1, bars2, bars3]:
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., h + 0.4,
                    str(round(h, 1)) + '%', ha='center', va='bottom', fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(categories, fontsize=11)
    ax.set_ylabel('Proportion (%)', fontsize=12)
    ax.set_ylim(0, 80)
    ax.set_title('Repartition des types de caracteres\nTrain vs LSTM vs GRU (10 000 mots generes)', fontsize=13, fontweight='bold', pad=12)
    ax.legend(fontsize=11)
    plt.tight_layout()
    out2 = os.path.join(args.graphs, 'cmp_types.png')
    plt.savefig(out2, dpi=150, bbox_inches='tight')
    plt.close()
    print("  Sauvegarde : " + out2, flush=True)

    # ── Graphique 3 : Frequence Top 15 caracteres ─────────────
    print("  Graphique 3 : Frequence Top 15 caracteres...", flush=True)

    def char_freq(pwds, chars):
        all_c = ''.join(pwds)
        t     = len(all_c)
        c     = Counter(all_c)
        return [c.get(ch, 0) / t * 100 for ch in chars]

    top15 = [c for c, _ in Counter(''.join(train)).most_common(15)]
    x     = np.arange(len(top15))

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.bar(x - w, char_freq(train, top15), width=w, color=C_TRAIN, alpha=ALPHA, label='Train (reference)')
    ax.bar(x,     char_freq(lstm,  top15), width=w, color=C_LSTM,  alpha=ALPHA, label='LSTM genere')
    ax.bar(x + w, char_freq(gru,   top15), width=w, color=C_GRU,   alpha=ALPHA, label='GRU genere')
    ax.set_xticks(x)
    ax.set_xticklabels(['"' + c + '"' for c in top15], fontsize=11)
    ax.set_xlabel('Caractere', fontsize=12)
    ax.set_ylabel('Frequence relative (%)', fontsize=12)
    ax.set_title('Frequence des Top 15 caracteres\nTrain vs LSTM vs GRU (10 000 mots generes)', fontsize=13, fontweight='bold', pad=12)
    ax.legend(fontsize=11)
    plt.tight_layout()
    out3 = os.path.join(args.graphs, 'cmp_freq.png')
    plt.savefig(out3, dpi=150, bbox_inches='tight')
    plt.close()
    print("  Sauvegarde : " + out3, flush=True)

    print("\n  Graphiques generes dans : " + args.graphs + "/", flush=True)
    print("    cmp_lengths.png", flush=True)
    print("    cmp_types.png", flush=True)
    print("    cmp_freq.png", flush=True)
    print("\n" + SEP + "\n", flush=True)