#!/bin/bash
#SBATCH --job-name=wavelet_train
#SBATCH --output=wavelet_train_%j.out
#SBATCH --error=wavelet_train_%j.err
#SBATCH --partition=gpu
#SBATCH --gres=shard:H100:48
#SBATCH --cpus-per-task=4
#SBATCH --time=48:00:00
#SBATCH --mem=32G

# Usage:  sbatch hpc/train_wavelet_stages.sh
# Edit the hard-coded data/checkpoint paths at the top of the Python script first.
module load anaconda3-2024.2
source ~/.bashrc
conda activate gan

cd "${SLURM_SUBMIT_DIR:-.}"
python src/wavelet_vae_gan/stage1_train.py --resume --wandb          # base, 100 epochs
# python src/wavelet_vae_gan/stage2_retune.py --resume --wandb --epochs 30   # retune
# python src/wavelet_vae_gan/stage3_finetune.py --resume --wandb --epochs 20 # fine-tune
