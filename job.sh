#!/bin/bash
#SBATCH --job-name=password_factory
#SBATCH --output=logs/train_%j.log
#SBATCH --error=logs/train_%j.err
#SBATCH --partition=gpu
#SBATCH --gres=gpu:tesla_p100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00

echo "============================================"
echo "  JOB ID     : $SLURM_JOB_ID"
echo "  NOEUD      : $SLURMD_NODENAME"
echo "  GPU        : $CUDA_VISIBLE_DEVICES"
echo "  DEBUT      : $(date)"
echo "============================================"

# Activer l'environnement conda
source ~/miniconda3/etc/profile.d/conda.sh
conda activate password_factory

# Verifier que le GPU est bien visible
nvidia-smi

# Aller dans le dossier projet
cd ~/projet/final

# Creer le dossier logs si inexistant
mkdir -p logs

# Lancer l'entrainement
# python train.py --model both --epochs 100 --hidden_dim 256 --patience 15
# python transformer_model.py
# python training.py --model_type gru --trainEval train \
#   --trainingData train.txt --evalData eval.txt \
#   --model models/gru.pt --max_epochs 100000
# python -u factory_pro_v2.py
# python factory_one_layer.py
# python train_gru_lstm.py
# python train_transformer.py
python export_metrics.py
echo "============================================"
echo "  FIN : $(date)"
echo "============================================"
