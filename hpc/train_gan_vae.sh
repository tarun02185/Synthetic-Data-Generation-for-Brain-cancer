#!/bin/bash
#SBATCH --job-name=ganvae_train
#SBATCH --output=ganvae_train_%j.out
#SBATCH --error=ganvae_train_%j.err
#SBATCH --partition=gpu
#SBATCH --gres=shard:H100:48
#SBATCH --cpus-per-task=4
#SBATCH --time=48:00:00
#SBATCH --mem=32G

# Usage:  sbatch hpc/train_gan_vae.sh
# Edit the hard-coded data/checkpoint paths at the top of the Python script first.
module load anaconda3-2024.2
source ~/.bashrc
conda activate gan

cd "${SLURM_SUBMIT_DIR:-.}"
python src/gan_vae/train_progressive_gan_vae.py
