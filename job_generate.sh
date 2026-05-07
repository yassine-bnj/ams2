#!/bin/bash
#SBATCH --job-name=pwd_generate
#SBATCH --output=logs/generate_%j.log
#SBATCH --error=logs/generate_%j.err
#SBATCH --partition=gpu
#SBATCH --gres=gpu:tesla_p100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00

echo "============================================"
echo "  JOB ID     : $SLURM_JOB_ID"
echo "  NOEUD      : $SLURMD_NODENAME"
echo "  GPU        : $CUDA_VISIBLE_DEVICES"
echo "  DEBUT      : $(date)"
echo "============================================"

# Activer l'environnement conda
source ~/miniconda3/etc/profile.d/conda.sh
conda activate password_factory

cd ~/projet/final
mkdir -p logs
# python generate.py \
#     --model results_full_version1/gru.pth \
#     --n 100000

# python generate.py \
#     --model results_full_version1/gru.pth \
#     --n 1000000
python generate.py --model results_full_version1/lstm.pth --n 100000
python generate.py --model results_full_version1/lstm.pth --n 1000000