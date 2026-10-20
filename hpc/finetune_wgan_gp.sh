#!/bin/bash
#SBATCH --job-name=wgan_finetune
#SBATCH --output=wgan_finetune_%j.out
#SBATCH --error=wgan_finetune_%j.err
#SBATCH --partition=gpu
#SBATCH --gres=shard:H100:48
#SBATCH --cpus-per-task=4
#SBATCH --time=48:00:00
#SBATCH --mem=32G

# Usage:  sbatch hpc/finetune_wgan_gp.sh
# Edit the hard-coded data/checkpoint paths at the top of the Python script first.
module load anaconda3-2024.2
source ~/.bashrc
conda activate gan

cd "${SLURM_SUBMIT_DIR:-.}"
python src/wgan_gp/finetune_wgan_gp.py
