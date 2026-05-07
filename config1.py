# # Configuration globale du projet

# # Chemins des fichiers
# TRAIN_FILE = "train.txt"
# EVAL_FILE = "eval.txt"
# OUTPUT_DIR = "analyses"

# # Paramètres du modèle
# VOCAB_SIZE = 100  # Taille du vocabulaire (caractères uniques)
# MAX_LENGTH = 50   # Longueur maximale des mots de passe
# EMBEDDING_DIM = 128
# HIDDEN_DIM = 256
# NUM_LAYERS = 3
# DROPOUT = 0.2

# # Paramètres d'entraînement
# BATCH_SIZE = 256
# EPOCHS = 50
# LEARNING_RATE = 0.001
# SEQUENCE_LENGTH = 20

# # Génération
# TEMPERATURE = 1.2  # Contrôle la créativité (0.5-1.2)

# # complexité , entropie 

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Configuration optimisée pour la génération de mots de passe
"""

# Chemins
TRAIN_FILE = "train.txt"
EVAL_FILE = "eval.txt"
OUTPUT_DIR = "generated_passwords"

# Paramètres du modèle (AUGMENTÉS pour meilleure capacité)
VOCAB_SIZE = 100
MAX_LENGTH = 50
EMBEDDING_DIM = 128
HIDDEN_DIM = 512          # Augmenté de 256 à 512
NUM_LAYERS = 2            # Augmenté de 1 à 2 (nécessaire pour dropout)
DROPOUT = 0.2

# Entraînement (AUGMENTÉ pour meilleure convergence)
BATCH_SIZE = 64
EPOCHS = 50               # Augmenté de 20 à 50
LEARNING_RATE = 0.001
SEQUENCE_LENGTH = 20

# Génération (CORRIGÉ pour plus de diversité)
TEMPERATURE = 1.5         # Augmenté de 0.8 à 1.5
NUM_PASSWORDS = 10000

# Données (CRITIQUE : utiliser TOUT le corpus)
USE_FULL_CORPUS = True    # TRUE pour utiliser les 375k mots de passe
SAMPLE_SIZE = 375853      # Taille complète du corpus